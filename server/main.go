// Datalake 3.0 face bundle issuance server.
//
// Endpoints:
//   POST /v1/bundles               { siteId, ttlDays, grace, deviceId(hex),
//                                    devicePubKey(b64), subjects: [
//                                      { subjectId, embedding(b64-512-f32) }
//                                    ] }
//                                  → application/cbor  (raw bundle blob)
//   POST /v1/devices/register      { devicePubKey(b64) } → { deviceId(hex) }
//   GET  /v1/health                → "ok"
//
// Server holds an Ed25519 signing key loaded from $DLF_SIGNING_KEY (raw
// 64-byte file). The SDK build-time embeds the matching pubkey.
//
// The server is intentionally minimal — bundle issuance is a pure
// function of inputs + the signing key. Authentication and rate
// limiting belong in the Datalake API gateway layer in front.

package main

import (
	"crypto/ed25519"
	"crypto/rand"
	"encoding/base64"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net/http"
	"os"
	"time"

	"nhai.gov.in/datalake/face-server/bundle"
)

type issueReq struct {
	SiteID       string `json:"siteId"`
	TTLDays      int    `json:"ttlDays"`
	Grace        bool   `json:"grace"`
	DeviceID     string `json:"deviceId"`     // hex(32)
	DevicePubKey string `json:"devicePubKey"` // base64(32)
	Subjects     []struct {
		SubjectID string `json:"subjectId"`
		Embedding string `json:"embedding"` // base64(2048) — 512 f32 little-endian
	} `json:"subjects"`
}

type registerReq struct {
	DevicePubKey string `json:"devicePubKey"`
}
type registerResp struct {
	DeviceID string `json:"deviceId"`
}

type server struct {
	signing ed25519.PrivateKey
}

func main() {
	addr := os.Getenv("DLF_ADDR")
	if addr == "" {
		addr = ":8080"
	}
	keyPath := os.Getenv("DLF_SIGNING_KEY")
	if keyPath == "" {
		log.Fatal("set DLF_SIGNING_KEY to the path of a 64-byte Ed25519 secret key")
	}
	raw, err := os.ReadFile(keyPath)
	if err != nil {
		log.Fatalf("load signing key: %v", err)
	}
	if len(raw) != ed25519.PrivateKeySize {
		log.Fatalf("signing key must be %d bytes (got %d)",
			ed25519.PrivateKeySize, len(raw))
	}
	s := &server{signing: raw}

	mux := http.NewServeMux()
	mux.HandleFunc("/v1/health", s.health)
	mux.HandleFunc("/v1/bundles", s.issueBundle)
	mux.HandleFunc("/v1/devices/register", s.registerDevice)

	log.Printf("face-server listening on %s", addr)
	if err := http.ListenAndServe(addr, mux); err != nil {
		log.Fatal(err)
	}
}

func (s *server) health(w http.ResponseWriter, r *http.Request) {
	io.WriteString(w, "ok")
}

func (s *server) registerDevice(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req registerReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "bad json", http.StatusBadRequest)
		return
	}
	pub, err := base64.StdEncoding.DecodeString(req.DevicePubKey)
	if err != nil || len(pub) != 32 {
		http.Error(w, "devicePubKey must be base64(32)", http.StatusBadRequest)
		return
	}
	// DeviceID is a server-issued random 32-byte token. The SDK keeps
	// it bound to its X25519 keypair via the keystore.
	id := make([]byte, 32)
	if _, err := rand.Read(id); err != nil {
		http.Error(w, "rand", http.StatusInternalServerError)
		return
	}
	// In production, persist (deviceId, pub) here; the SDK presents
	// deviceId in subsequent bundle-issuance requests.
	w.Header().Set("Content-Type", "application/json")
	json.NewEncoder(w).Encode(registerResp{DeviceID: hex.EncodeToString(id)})
}

func (s *server) issueBundle(w http.ResponseWriter, r *http.Request) {
	if r.Method != http.MethodPost {
		http.Error(w, "method not allowed", http.StatusMethodNotAllowed)
		return
	}
	var req issueReq
	if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
		http.Error(w, "bad json: "+err.Error(), http.StatusBadRequest)
		return
	}
	if req.SiteID == "" {
		http.Error(w, "siteId required", http.StatusBadRequest)
		return
	}
	if req.TTLDays <= 0 {
		req.TTLDays = 30
	}
	devID, err := hex.DecodeString(req.DeviceID)
	if err != nil || len(devID) != bundle.DeviceIDBytes {
		http.Error(w, "deviceId must be 64 hex chars", http.StatusBadRequest)
		return
	}
	devPub, err := base64.StdEncoding.DecodeString(req.DevicePubKey)
	if err != nil || len(devPub) != bundle.X25519PubBytes {
		http.Error(w, "devicePubKey must be base64(32)", http.StatusBadRequest)
		return
	}

	subs := make([]bundle.Subject, 0, len(req.Subjects))
	for i, raw := range req.Subjects {
		embBytes, err := base64.StdEncoding.DecodeString(raw.Embedding)
		if err != nil {
			http.Error(w, fmt.Sprintf("subject %d: base64 decode", i),
				http.StatusBadRequest)
			return
		}
		if len(embBytes) != bundle.EmbeddingDim*4 {
			http.Error(w, fmt.Sprintf(
				"subject %d: embedding must be %d bytes (got %d)",
				i, bundle.EmbeddingDim*4, len(embBytes)),
				http.StatusBadRequest)
			return
		}
		var s bundle.Subject
		s.SubjectID = raw.SubjectID
		for j := 0; j < bundle.EmbeddingDim; j++ {
			bits := binary.LittleEndian.Uint32(embBytes[j*4 : j*4+4])
			s.Embedding[j] = math.Float32frombits(bits)
		}
		subs = append(subs, s)
	}

	now := time.Now().Unix()
	out, err := bundle.Issue(bundle.IssueParams{
		Subjects:     subs,
		SiteID:       req.SiteID,
		IssuedAt:     now,
		ExpiresAt:    now + int64(req.TTLDays)*86400,
		Grace:        req.Grace,
		DeviceID:     devID,
		DevicePubKey: devPub,
		SigningKey:   s.signing,
	})
	if err != nil {
		log.Printf("issue: %v", err)
		http.Error(w, "issue failed", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "application/cbor")
	w.Write(out)
}

