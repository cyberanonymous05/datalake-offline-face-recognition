# datalake-face-server — bundle issuance service

200-LOC Go service that mints signed gallery bundles for the Datalake
3.0 face SDK. Wire-compatible with the Python reference
(`src/datalake_face/bundle.py`) and the C++ core (`cpp/src/bundle.cpp`).

## Build & run

```bash
cd server
go build -o face-server .

# Generate a server signing keypair (one-time, vault this).
python3 -c "
from nacl.signing import SigningKey
sk = SigningKey.generate()
open('/etc/datalake/face-server.key','wb').write(sk.encode()+sk.verify_key.encode())
open('/etc/datalake/face-server.pub','wb').write(sk.verify_key.encode())
"

# The SDK build embeds /etc/datalake/face-server.pub at compile time.

DLF_SIGNING_KEY=/etc/datalake/face-server.key DLF_ADDR=:8080 ./face-server
```

## Endpoints

### `GET /v1/health` → `ok`

### `POST /v1/devices/register`
```json
{ "devicePubKey": "<base64 X25519 pubkey, 32 bytes>" }
```
→
```json
{ "deviceId": "<64 hex chars>" }
```
(Server should persist `(deviceId, pub)` and require it in subsequent
bundle requests. This skeleton only mints a random ID.)

### `POST /v1/bundles`  → `application/cbor`
```json
{
  "siteId": "SITE-A",
  "ttlDays": 30,
  "grace": false,
  "deviceId": "<hex 32 bytes>",
  "devicePubKey": "<base64 32 bytes>",
  "subjects": [
    {
      "subjectId": "alice",
      "embedding": "<base64 of 512 little-endian float32s>"
    }
  ]
}
```
Returns the raw signed bundle blob ready to send to the device.

## Verifier interop

The bundle blob this service produces verifies on both reference
implementations:

```bash
# After issuing /tmp/bundle.bin via the API above:
python3 -c "
from datalake_face.bundle import verify_and_open_bundle
# ... see server tests in repo
"

# C++:
XTEST_DIR=/tmp/dlf_xtest /path/to/cpp/build/cross_language_test
```

## What's NOT in this skeleton

This is the minimum issuance service. A production deployment adds:

- **Auth** — mTLS or signed JWTs in front of `/v1/bundles`. The
  Datalake API gateway is the natural home.
- **Persistence** — store `(deviceId, devicePubKey, lastIssuedAt)`
  and enforce that the requested `deviceId` matches a known one.
- **Subject lookup** — instead of accepting raw embeddings, accept a
  list of `subjectId` and look up the latest template per subject
  from your enrollment store.
- **Rate limiting** — bundles are expensive (CBOR + Ed25519 sign per
  request). Cap per-device requests/min.
- **Key custody** — `DLF_SIGNING_KEY` should live in an HSM or
  KMS-managed envelope. The current code reads from disk.
- **Audit logging** — every successful issuance should land in an
  append-only audit log keyed by `bundleId`.
- **Bundle revocation** — when a subject is fired or a device is
  lost, the next issuance run must omit them. Today this is
  client-driven via `purge()` on the SDK; a server-side revocation
  list is the durable answer.

## Why so small?

Bundle issuance is a pure function of inputs + signing key. By keeping
the service one HTTP handler and one crypto package, the security
review surface stays tiny and verifiable against the spec wire format.
