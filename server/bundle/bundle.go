// Package bundle implements the Datalake 3.0 face SDK gallery bundle
// format. Wire-compatible with src/datalake_face/bundle.py and the C++
// VerifyAndOpen in cpp/src/bundle.cpp.
//
// Layout (canonical CBOR map):
//   header (map)            // version, bundleId, deviceId, siteId, issuedAt,
//                           // expiresAt, grace, subjectCount
//   wrappedKey (bytes)      // libsodium sealed-box: X25519 + XSalsa20 + Poly1305
//   ciphertext (bytes)      // AES-256-GCM over CBOR(payload)
//   nonce (bytes, 12)
//   signature (bytes, 64)   // Ed25519 over header || "|" || wrappedKey ||
//                           //                  "|" || ciphertext || "|" || nonce
//
// Plaintext payload:
//   [ {sid: text, emb: bytes(512), scale: f32}, ... ]
package bundle

import (
	"crypto/aes"
	"crypto/cipher"
	"crypto/ed25519"
	"crypto/rand"
	"errors"
	"fmt"
	"math"

	"github.com/fxamacker/cbor/v2"
	"golang.org/x/crypto/nacl/box"
)

const (
	Version          = 1
	EmbeddingDim     = 512
	DeviceIDBytes    = 32
	BundleIDBytes    = 16
	NonceBytes       = 12
	AESKeyBytes      = 32
	Ed25519PubBytes  = 32
	Ed25519PrivBytes = ed25519.PrivateKeySize // 64
	X25519PubBytes   = 32
	SealedBoxOverhead = box.AnonymousOverhead // 48 bytes
)

// Subject is one person in the gallery.
type Subject struct {
	SubjectID string
	Embedding [EmbeddingDim]float32 // L2-normalized
}

// Header is the bundle's metadata. It's signed; tampering invalidates
// the bundle.
type Header struct {
	Version      uint8     `cbor:"version"`
	BundleID     []byte    `cbor:"bundleId"`
	DeviceID     []byte    `cbor:"deviceId"`
	SiteID       string    `cbor:"siteId"`
	IssuedAt     int64     `cbor:"issuedAt"`
	ExpiresAt    int64     `cbor:"expiresAt"`
	Grace        bool      `cbor:"grace"`
	SubjectCount uint32    `cbor:"subjectCount"`
}

type subjectRec struct {
	SID   string `cbor:"sid"`
	Emb   []byte `cbor:"emb"`
	Scale float32 `cbor:"scale"`
}

type outer struct {
	Header     Header `cbor:"header"`
	WrappedKey []byte `cbor:"wrappedKey"`
	Ciphertext []byte `cbor:"ciphertext"`
	Nonce      []byte `cbor:"nonce"`
	Signature  []byte `cbor:"signature"`
}

// IssueParams holds everything Issue needs.
type IssueParams struct {
	Subjects     []Subject
	SiteID       string
	IssuedAt     int64
	ExpiresAt    int64
	Grace        bool
	DeviceID     []byte // 32 bytes
	DevicePubKey []byte // X25519 pubkey, 32 bytes
	SigningKey   ed25519.PrivateKey
	BundleID     []byte // optional, 16 bytes; generated if nil
}

// Issue builds and returns a serialized signed bundle.
func Issue(p IssueParams) ([]byte, error) {
	if len(p.DeviceID) != DeviceIDBytes {
		return nil, fmt.Errorf("deviceId must be %d bytes", DeviceIDBytes)
	}
	if len(p.DevicePubKey) != X25519PubBytes {
		return nil, fmt.Errorf("devicePubKey must be %d bytes", X25519PubBytes)
	}
	if len(p.SigningKey) != Ed25519PrivBytes {
		return nil, fmt.Errorf("signingKey must be %d bytes", Ed25519PrivBytes)
	}

	// 1. Quantize embeddings to int8 with a single per-bundle scale.
	maxAbs := float32(1e-12)
	for i := range p.Subjects {
		for _, v := range p.Subjects[i].Embedding {
			a := absF(v)
			if a > maxAbs {
				maxAbs = a
			}
		}
	}
	scale := 127.0 / maxAbs
	recs := make([]subjectRec, len(p.Subjects))
	for i, s := range p.Subjects {
		row := make([]byte, EmbeddingDim)
		for j, v := range s.Embedding {
			q := int8(roundF(v * scale))
			row[j] = byte(q)
		}
		recs[i] = subjectRec{SID: s.SubjectID, Emb: row, Scale: scale}
	}

	em, err := cbor.CanonicalEncOptions().EncMode()
	if err != nil {
		return nil, err
	}
	plaintext, err := em.Marshal(recs)
	if err != nil {
		return nil, fmt.Errorf("encode payload: %w", err)
	}

	// 2. Random AES key + nonce; encrypt payload with AES-256-GCM.
	aesKey := make([]byte, AESKeyBytes)
	if _, err := rand.Read(aesKey); err != nil {
		return nil, err
	}
	nonce := make([]byte, NonceBytes)
	if _, err := rand.Read(nonce); err != nil {
		return nil, err
	}
	blk, err := aes.NewCipher(aesKey)
	if err != nil {
		return nil, err
	}
	gcm, err := cipher.NewGCMWithNonceSize(blk, NonceBytes)
	if err != nil {
		return nil, err
	}
	ciphertext := gcm.Seal(nil, nonce, plaintext, nil)

	// 3. Sealed-box wrap the AES key to the device pubkey.
	var devPub [32]byte
	copy(devPub[:], p.DevicePubKey)
	wrapped, err := box.SealAnonymous(nil, aesKey, &devPub, rand.Reader)
	if err != nil {
		return nil, fmt.Errorf("seal: %w", err)
	}
	zero(aesKey)

	// 4. Header.
	bid := p.BundleID
	if bid == nil {
		bid = make([]byte, BundleIDBytes)
		if _, err := rand.Read(bid); err != nil {
			return nil, err
		}
	} else if len(bid) != BundleIDBytes {
		return nil, fmt.Errorf("bundleId must be %d bytes", BundleIDBytes)
	}
	header := Header{
		Version:      Version,
		BundleID:     bid,
		DeviceID:     p.DeviceID,
		SiteID:       p.SiteID,
		IssuedAt:     p.IssuedAt,
		ExpiresAt:    p.ExpiresAt,
		Grace:        p.Grace,
		SubjectCount: uint32(len(p.Subjects)),
	}
	headerCBOR, err := em.Marshal(header)
	if err != nil {
		return nil, err
	}

	// 5. Sign.
	signed := signedBytes(headerCBOR, wrapped, ciphertext, nonce)
	sig := ed25519.Sign(p.SigningKey, signed)

	out := outer{
		Header:     header,
		WrappedKey: wrapped,
		Ciphertext: ciphertext,
		Nonce:      nonce,
		Signature:  sig,
	}
	return em.Marshal(out)
}

// signedBytes returns the exact byte string that gets Ed25519-signed.
// Must match src/datalake_face/bundle.py _signed_bytes byte-for-byte.
func signedBytes(headerCBOR, wrapped, ct, nonce []byte) []byte {
	out := make([]byte, 0,
		len(headerCBOR)+len(wrapped)+len(ct)+len(nonce)+3)
	out = append(out, headerCBOR...)
	out = append(out, '|')
	out = append(out, wrapped...)
	out = append(out, '|')
	out = append(out, ct...)
	out = append(out, '|')
	out = append(out, nonce...)
	return out
}

func zero(b []byte) {
	for i := range b {
		b[i] = 0
	}
}

func absF(x float32) float32 { return float32(math.Abs(float64(x))) }
func roundF(x float32) float32 {
	if x > 127 {
		return 127
	}
	if x < -127 {
		return -127
	}
	return float32(math.Round(float64(x)))
}

var ErrMalformed = errors.New("bundle: malformed")
