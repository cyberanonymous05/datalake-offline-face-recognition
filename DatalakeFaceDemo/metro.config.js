const path = require('path');
const {getDefaultConfig, mergeConfig} = require('@react-native/metro-config');

// The @nhai/datalake-face library is symlinked into node_modules from the
// repo's reactnative/ folder. Metro doesn't follow that symlink by
// default, so we watch the real library folder and map the package +
// dedupe React/React-Native to the app's copies.
const libRoot = path.resolve(__dirname, '..', 'reactnative');

const config = {
  watchFolders: [libRoot],
  resolver: {
    unstable_enableSymlinks: true,
    // Map the library package to its real folder, and resolve ALL of the
    // library's other deps (react, react-native, @babel/runtime, …) from
    // the app's node_modules (the library folder has none of its own).
    extraNodeModules: new Proxy(
      {'@nhai/datalake-face': libRoot},
      {
        get: (target, name) =>
          name in target
            ? target[name]
            : path.join(__dirname, 'node_modules', name),
      },
    ),
  },
};

module.exports = mergeConfig(getDefaultConfig(__dirname), config);
