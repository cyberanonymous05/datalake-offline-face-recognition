/**
 * @format
 */

import 'react-native';
import React from 'react';
import App from '../App';

// Note: import explicitly to use the types shipped with jest.
import {it} from '@jest/globals';

// Note: test renderer must be required after react-native.
import renderer, {act} from 'react-test-renderer';

it('renders correctly', async () => {
  // App mounts an effect that calls Sync.startAutoSync (which starts the
  // SyncEngine) and refreshPending (async queue reads). Wrap in act + flush
  // a tick so those run while the Jest environment is still alive, instead
  // of as floating promises during teardown.
  let tree: renderer.ReactTestRenderer;
  await act(async () => {
    tree = renderer.create(<App />);
    await Promise.resolve();
  });
  act(() => {
    tree.unmount();
  });
});
