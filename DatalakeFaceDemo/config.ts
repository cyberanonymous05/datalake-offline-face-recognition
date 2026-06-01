/**
 * In a real build this is generated from the build-pinned Ed25519
 * public key (base64 → Uint8Array). For the hackathon demo, point
 * this at the same `server.pub` file the Go service writes; the host
 * Datalake build wires this through `react-native-config`.
 */
export const SERVER_PUB_KEY: Uint8Array = new Uint8Array(32);

/**
 * AWS sync endpoint. Default = local mock (`node aws/local-server.mjs`).
 *   Android emulator/device: `adb reverse tcp:3001 tcp:3001` then keep localhost.
 *   iOS device: replace localhost with your Mac's LAN IP.
 * To use real AWS: deploy `aws/deploy.sh` and paste the printed
 * `https://<id>.execute-api.<region>.amazonaws.com/events` here.
 */
export const AWS_ENDPOINT = 'http://localhost:3001/events';
export const SITE_ID = 'SITE-DEMO';
export const SDK_VER = '1.2.0';
export const BATCH_SIZE = 50;
