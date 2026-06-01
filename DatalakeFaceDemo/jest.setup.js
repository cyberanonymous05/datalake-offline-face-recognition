/* Jest setup: stub native modules so the SDK + RN community modules
   import cleanly in the Node test environment. */

// AsyncStorage official mock.
jest.mock('@react-native-async-storage/async-storage', () =>
  require('@react-native-async-storage/async-storage/jest/async-storage-mock'),
);

// NetInfo: default to "online".
jest.mock('@react-native-community/netinfo', () => ({
  fetch: jest.fn(async () => ({ isConnected: true, isInternetReachable: true })),
  addEventListener: jest.fn(() => () => {}),
}));

// Camera picker: no-op so App.tsx imports.
jest.mock('react-native-image-picker', () => ({
  launchCamera: jest.fn(async () => ({ assets: [] })),
}));

// The native DatalakeFace module — register a stub on NativeModules so the
// package's resolveNative() succeeds. Methods are jest.fn()s; per-test code
// overrides return values as needed.
const { NativeModules } = require('react-native');
NativeModules.DatalakeFace = {
  initialize: jest.fn(async () => undefined),
  deviceId: jest.fn(async () => ''),
  devicePubKey: jest.fn(async () => ''),
  enqueueAuditEvent: jest.fn(async () => undefined),
  drainAuditQueue: jest.fn(async () => '[]'),
  purgeAuditEntries: jest.fn(async () => undefined),
  getDataInventory: jest.fn(async () =>
    '{"cachedBundles":0,"subjectsCached":0,"tamperJournalEvents":0,"storageBytes":0,"oldestBundleIssuedAt":null}'),
  purge: jest.fn(async () => undefined),
  benchmarkEmbed: jest.fn(async () => 12.3),
  enrollFromImage: jest.fn(async () => true),
  identifyFromImage: jest.fn(async () => '{"match":false,"name":"","score":0,"second":0}'),
  probe: jest.fn(async () => '{"face":false,"x":0,"y":0,"w":0,"h":0,"yaw":0,"smile":0,"iod":0}'),
};
