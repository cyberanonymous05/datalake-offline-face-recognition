/**
 * The host app fetches the signed gallery bundle from the Datalake
 * server when network is available and stores it locally. The SDK
 * verifies the signature on every read.
 *
 * For the demo, swap this with bytes loaded via `react-native-fs`
 * from `<documents>/site_a.bundle`.
 */
export const SITE_A_BUNDLE: Uint8Array = new Uint8Array(0);
