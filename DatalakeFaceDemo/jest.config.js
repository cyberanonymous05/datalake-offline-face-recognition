module.exports = {
  preset: 'react-native',
  setupFiles: ['<rootDir>/jest.setup.js'],
  transformIgnorePatterns: [
    'node_modules/(?!(' +
      '@react-native' +
      '|react-native' +
      '|@react-native-community' +
      '|@react-native-async-storage' +
      '|react-native-image-picker' +
      '|@nhai/datalake-face' +
    ')/)',
  ],
  moduleNameMapper: {
    // The SDK is a file: dependency whose lib/ is not pre-built; point
    // Jest directly at the TypeScript source entry point.
    '^@nhai/datalake-face$':
      '<rootDir>/node_modules/@nhai/datalake-face/src/index.ts',
  },
  // The SDK is a symlink (file: dep) whose real path has no node_modules;
  // make the app's node_modules visible from any resolved location.
  modulePaths: ['<rootDir>/node_modules'],
};
