/**
 * Datalake 3.0 — Face attendance demo.
 *
 * Demonstrates the full offline flow:
 *   1. Initialize SDK with the embedded server public key.
 *   2. Open the camera (react-native-vision-camera) and capture 5
 *      frames over ~600 ms while showing the active-liveness prompt
 *      ("Blink + turn slightly").
 *   3. Run `identify` against a locally cached, signed gallery bundle.
 *   4. Surface match / reason codes to the operator.
 *   5. Enqueue an audit event; the SyncEngine drains it to AWS the
 *      next time network is available.
 *
 * Camera-frame conversion (YUV → BGR) happens in the host app — the
 * vision-camera frame processor below shows the shape. In a real
 * Datalake build the host already has this code; the snippet is here
 * to make the demo runnable end-to-end.
 */

import React, { useCallback, useEffect, useRef, useState } from 'react';
import {
  Alert,
  Button,
  SafeAreaView,
  StyleSheet,
  Text,
  View,
} from 'react-native';
import {
  DatalakeFace,
  HttpsUploader,
  SyncEngine,
  type FaceFrame,
  type IdentifyResult,
} from '@nhai/datalake-face';

// ── Configuration that comes from the host app (not vendored here) ──

/** 32-byte Ed25519 public key embedded in the host Datalake app at build time. */
import { SERVER_PUB_KEY } from './config';
/** Bundled signed gallery for SITE-A, fetched and stored by the host. */
import { SITE_A_BUNDLE } from './galleryBundle';
import { captureFrames } from './camera';

export default function App() {
  const [ready, setReady] = useState(false);
  const [status, setStatus] = useState<string>('idle');
  const [result, setResult] = useState<IdentifyResult | null>(null);
  const syncRef = useRef<SyncEngine | null>(null);

  useEffect(() => {
    (async () => {
      await DatalakeFace.initialize({
        serverPubKey: SERVER_PUB_KEY,   // Uint8Array(32)
        logLevel: 'warn',
      });
      // Ingest the locally cached bundle so identify() can use it.
      await DatalakeFace.ingestBundle(SITE_A_BUNDLE, 'SITE-A');
      // Start the AWS sync engine — runs whenever the app foregrounds
      // and a network is available.
      syncRef.current = new SyncEngine({
        uploader: new HttpsUploader(
          'https://api.datalake.nhai.gov.in/v1/face/audit',
          { headers: { 'x-app': 'datalake-3.0' } },
        ),
        batchSize: 25,
        onCycle: (info) =>
          console.log(`[sync] drained=${info.drained} uploaded=${info.uploaded}`),
      });
      await syncRef.current.start();
      setReady(true);
    })().catch((e) => {
      Alert.alert('SDK init failed', String(e));
    });
    return () => { syncRef.current?.stop(); };
  }, []);

  const onIdentify = useCallback(async () => {
    if (!ready) return;
    setStatus('capturing');
    setResult(null);
    try {
      const frames: FaceFrame[] = await captureFrames({
        target: 5,
        windowMs: 1500,
        prompt: 'Blink and slightly turn your head',
      });
      setStatus('analysing');
      const t0 = Date.now();
      const r = await DatalakeFace.identify({
        bundle: SITE_A_BUNDLE,
        siteId: 'SITE-A',
        frames,
        policy: 'standard',
      });
      const elapsed = Date.now() - t0;
      setResult(r);
      setStatus(`done in ${elapsed} ms`);

      // Enqueue an audit event. The SyncEngine drains it later.
      await DatalakeFace.enqueueAuditEvent({
        eventId: cryptoRandomId(),
        kind: 'identify',
        timestampMs: Date.now(),
        context: { siteId: 'SITE-A', policy: 'standard' },
        outcome: {
          match: r.match,
          topSubjectId: r.topK[0]?.subjectId ?? null,
          topScore: r.topK[0]?.score ?? null,
          livenessMode: r.livenessMode,
          livenessScore: r.livenessScore,
          reasonCodes: r.reasonCodes,
          elapsedMs: elapsed,
        },
      });
    } catch (e: any) {
      setStatus(`error: ${e.code ?? 'UNKNOWN'}`);
      Alert.alert('Identify failed', e.message ?? String(e));
    }
  }, [ready]);

  return (
    <SafeAreaView style={styles.root}>
      <Text style={styles.title}>Datalake 3.0 · Face Attendance</Text>
      <Text style={styles.sub}>SDK: {ready ? 'ready' : 'initializing…'}</Text>
      <Text style={styles.sub}>Status: {status}</Text>
      <View style={{ marginVertical: 24 }}>
        <Button title="Identify me" onPress={onIdentify} disabled={!ready} />
      </View>
      {result && (
        <View style={styles.result}>
          <Text style={styles.resultLine}>
            match: <Text style={{ fontWeight: '700' }}>{String(result.match)}</Text>
          </Text>
          <Text style={styles.resultLine}>
            top: {result.topK[0]?.subjectId ?? '—'} (
            {result.topK[0]?.score.toFixed(3) ?? '?'})
          </Text>
          <Text style={styles.resultLine}>
            liveness: {result.livenessMode} {result.livenessScore.toFixed(2)}
          </Text>
          <Text style={styles.resultLine}>
            reasons: {result.reasonCodes.join(', ')}
          </Text>
        </View>
      )}
    </SafeAreaView>
  );
}

function cryptoRandomId(): string {
  // 128-bit random id (hex). Good enough as an idempotency key.
  const a = new Uint8Array(16);
  // RN crypto.getRandomValues is available in 0.71+.
  // @ts-ignore
  globalThis.crypto.getRandomValues(a);
  return Array.from(a, (b) => b.toString(16).padStart(2, '0')).join('');
}

const styles = StyleSheet.create({
  root: { flex: 1, padding: 24, backgroundColor: '#f6f6f7' },
  title: { fontSize: 20, fontWeight: '700' },
  sub: { marginTop: 6, color: '#444' },
  result: { backgroundColor: '#fff', borderRadius: 8, padding: 16, marginTop: 8 },
  resultLine: { marginVertical: 2, fontFamily: 'Menlo' },
});
