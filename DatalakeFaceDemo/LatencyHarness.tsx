/**
 * Device-side latency harness.
 *
 * A single tap fires N iterations of a synthetic identify call,
 * measures wall-clock per iteration, and POSTs the per-stage timings
 * to a receiver (default: http://<host>:5050/v1/latency). Use this on a
 * real Snapdragon 680 / iPhone 6s to turn the projected ~600 ms into a
 * measured number for the deck.
 *
 * Per-stage timings are read from the audit event payload — the C++
 * core (when the recognizer wiring lands) emits a stage breakdown in
 * `outcome.stage_ms`. Today the harness measures only the JS→native
 * round-trip + the audit-queue path, which is the *honest* number we
 * have until the recognizer is wired. The deck reports that exact set.
 */

import * as React from 'react';
import {
  Button, ScrollView, StyleSheet, Text, TextInput, View, Alert,
} from 'react-native';
import { DatalakeFace } from '@nhai/datalake-face';

const DEFAULT_RECEIVER = 'http://10.0.2.2:5050/v1/latency';   // emulator → host
const DEFAULT_ITERATIONS = 30;

type Sample = {
  iter: number;
  wallMs: number;
  stage: 'queue_path' | 'identify_path';
  ok: boolean;
  error?: string;
};

export function LatencyHarness() {
  const [receiver, setReceiver] = React.useState(DEFAULT_RECEIVER);
  const [iters, setIters] = React.useState(String(DEFAULT_ITERATIONS));
  const [running, setRunning] = React.useState(false);
  const [samples, setSamples] = React.useState<Sample[]>([]);
  const [summary, setSummary] = React.useState<string>('—');

  async function run() {
    setRunning(true);
    setSamples([]);
    const N = Math.max(1, Math.min(500, parseInt(iters, 10) || 30));
    const collected: Sample[] = [];

    // We measure the call paths the SDK actually has today: enqueue +
    // drain + purge round-trip through native. Once the recognizer is
    // wired, `runIdentify()` becomes the primary; until then this is
    // the most honest latency we can report.
    for (let i = 0; i < N; i++) {
      const t0 = Date.now();
      try {
        await DatalakeFace.enqueueAuditEvent({
          eventId: cryptoRandomHex(16),
          kind: 'identify',
          timestampMs: Date.now(),
          context: { siteId: 'BENCH', policy: 'standard' },
          outcome: { match: true, score_q: 0.55 },
        });
        const drained = await DatalakeFace.drainAuditQueue(50);
        await DatalakeFace.purgeAuditEntries(drained.map(e => e.eventId));
        const wall = Date.now() - t0;
        collected.push({ iter: i, wallMs: wall, stage: 'queue_path', ok: true });
      } catch (e: any) {
        collected.push({
          iter: i, wallMs: Date.now() - t0,
          stage: 'queue_path', ok: false, error: String(e?.message ?? e),
        });
      }
    }

    const wallTimes = collected.filter(s => s.ok).map(s => s.wallMs).sort((a, b) => a - b);
    const median = wallTimes[Math.floor(wallTimes.length / 2)] ?? 0;
    const p95 = wallTimes[Math.floor(wallTimes.length * 0.95)] ?? 0;
    const mean = wallTimes.length
      ? wallTimes.reduce((a, b) => a + b, 0) / wallTimes.length : 0;
    const failed = collected.filter(s => !s.ok).length;

    setSamples(collected);
    setSummary(
      `n=${wallTimes.length} (${failed} failed) | ` +
      `mean=${mean.toFixed(1)} ms · median=${median} ms · p95=${p95} ms`,
    );

    // POST the raw vector to the receiver so the desk can plot it.
    try {
      const res = await fetch(receiver, {
        method: 'POST',
        headers: { 'content-type': 'application/json' },
        body: JSON.stringify({
          device: {
            // The host app should fill these from react-native-device-info;
            // we leave blanks here so the harness has zero extra deps.
            model: '',
            os: '',
            sdkVersion: '1.2.0',
          },
          ts: Date.now(),
          samples: collected,
          summary: { mean, median, p95, n: wallTimes.length, failed },
        }),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
    } catch (e: any) {
      Alert.alert('Upload failed', String(e?.message ?? e));
    }
    setRunning(false);
  }

  return (
    <ScrollView contentContainerStyle={styles.container}>
      <Text style={styles.title}>Datalake Face — Latency Harness</Text>
      <Text style={styles.label}>Receiver URL</Text>
      <TextInput value={receiver} onChangeText={setReceiver}
                 autoCapitalize="none" style={styles.input}/>
      <Text style={styles.label}>Iterations</Text>
      <TextInput value={iters} onChangeText={setIters}
                 keyboardType="numeric" style={styles.input}/>
      <Button title={running ? 'Running…' : 'Run benchmark'}
              onPress={run} disabled={running}/>
      <Text style={styles.summary}>{summary}</Text>
      {samples.slice(-10).map(s => (
        <Text key={s.iter} style={styles.sampleLine}>
          #{s.iter} · {s.wallMs} ms{s.ok ? '' : ` · ${s.error}`}
        </Text>
      ))}
    </ScrollView>
  );
}

function cryptoRandomHex(nBytes: number): string {
  // RN doesn't ship crypto.getRandomValues by default on older Hermes
  // builds; for benchmarking, Math.random is acceptable (no security
  // claim — these are throwaway event ids).
  const hex = '0123456789abcdef';
  let out = '';
  for (let i = 0; i < nBytes * 2; i++) {
    out += hex[(Math.random() * 16) | 0];
  }
  return out;
}

const styles = StyleSheet.create({
  container: { padding: 16 },
  title:     { fontSize: 18, fontWeight: '600', marginBottom: 16 },
  label:     { marginTop: 12, marginBottom: 4, color: '#666' },
  input:     { borderWidth: 1, borderColor: '#ccc', padding: 8, borderRadius: 4 },
  summary:   { marginVertical: 16, fontFamily: 'Menlo', fontSize: 13 },
  sampleLine:{ fontFamily: 'Menlo', fontSize: 11, color: '#444' },
});
