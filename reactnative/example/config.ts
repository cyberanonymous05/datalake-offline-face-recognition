/**
 * In a real build this is generated from the build-pinned Ed25519
 * public key (base64 → Uint8Array). For the hackathon demo, point
 * this at the same `server.pub` file the Go service writes; the host
 * Datalake build wires this through `react-native-config`.
 */
export const SERVER_PUB_KEY: Uint8Array = new Uint8Array(32);
