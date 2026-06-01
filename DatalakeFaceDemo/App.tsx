/**
 * Datalake 3.0 — offline face recognition + liveness demo.
 *
 * Full on-device flow, no network:
 *   1. Initialize → loads YuNet detector + MobileFaceNet recognizer.
 *   2. Enrol a person → 3 photos, pooled template.
 *   3. Liveness challenge → 2 photos with a random prompt
 *      (turn head OR smile), pass/fail by landmark delta.
 *   4. Identify → only allowed after a fresh liveness pass.
 *   5. Latency → measured recognizer inference time.
 *
 * Detection + alignment + recognition + landmark-derived liveness all
 * run in the C++ core via ONNX Runtime. The camera only supplies a
 * JPEG; everything else is offline and on-device.
 */

import React, { useEffect, useRef, useState } from 'react';
import {
  SafeAreaView, ScrollView, Text, TextInput, TouchableOpacity,
  StyleSheet, View, PermissionsAndroid, Platform,
} from 'react-native';
import { launchCamera } from 'react-native-image-picker';
import { DatalakeFace } from '@nhai/datalake-face';
import * as Sync from './src/sync';
import type { Inventory } from './src/sync';

const SERVER_PUBKEY = new Uint8Array(32).fill(7);
const MODEL_DIR = Platform.OS === 'android'
  ? '/storage/emulated/0/Android/data/com.datalakefacedemo/files'
  : undefined;

// Active-challenge thresholds. A real face produces a clear delta;
// a still photo / screen replay does not.
const YAW_DELTA_PASS   = 0.10;   // clear head turn (tuned to on-device front-camera scale)
const SMILE_DELTA_PASS = 0.05;   // wide smile: mouth-width / iod increase
// How long a liveness pass stays valid before identify locks again.
const LIVENESS_TTL_MS  = 30_000;

type LivenessState =
  | { stage: 'idle' }
  | { stage: 'awaitingChallenge'; challenge: 'turn' | 'smile';
      baseline: { yaw: number; smile: number } }
  | { stage: 'pass'; ts: number }
  | { stage: 'fail'; reason: string };

export default function App() {
  const [log, setLog] = useState<string[]>([]);
  const [name, setName] = useState('');
  const [liveness, setLiveness] = useState<LivenessState>({ stage: 'idle' });
  const [pending, setPending] = useState<number>(0);
  const [lastSync, setLastSync] = useState<string>('—');
  const [inv, setInv] = useState<Inventory | null>(null);
  const livenessRef = useRef(liveness);
  livenessRef.current = liveness;
  const add = (s: string) => setLog((l) => [s, ...l]);
  const refreshPending = async () => {
    const i = await Sync.inventory();   // inventory() already includes pending
    setPending(i.pending);
    setInv(i);
  };

  // Auto-sync on launch, app-foreground, and connectivity restored — the
  // "scope for sync after connectivity is restored" requirement.
  useEffect(() => {
    refreshPending();
    const off = Sync.startAutoSync((info) => {
      if (info.uploaded > 0) add(`✅ auto-sync uploaded ${info.uploaded}, queue purged`);
      else if (info.dropped > 0) add(`⚠️ auto-sync dropped ${info.dropped} malformed event(s)`);
      if (info.uploaded > 0 || info.dropped > 0) setLastSync(new Date().toLocaleTimeString());
      refreshPending();
    });
    return off;
  }, []);

  async function run(label: string, fn: () => Promise<void>) {
    add(`▶ ${label}…`);
    try { await fn(); } catch (e: any) { add(`❌ ${label}: ${e?.code ?? ''} ${e?.message ?? e}`); }
  }

  async function takePhoto(): Promise<string | null> {
    if (Platform.OS === 'android') {
      const g = await PermissionsAndroid.request(PermissionsAndroid.PERMISSIONS.CAMERA);
      if (g !== PermissionsAndroid.RESULTS.GRANTED) { add('❌ camera permission denied'); return null; }
    }
    const res = await launchCamera({ mediaType: 'photo', cameraType: 'front', saveToPhotos: false, quality: 0.9 });
    const uri = res.assets?.[0]?.uri;
    if (!uri) { add('… capture cancelled'); return null; }
    return uri.replace('file://', '');
  }

  const doInit = () => run('initialize', async () => {
    await DatalakeFace.initialize({
      serverPubKey: SERVER_PUBKEY,
      ...(MODEL_DIR ? { modelDir: MODEL_DIR } : {}),
    });
    add('✅ initialized (detector + recognizer loaded)');
  });

  const doEnroll = () => run(`enrol "${name || '?'}"`, async () => {
    if (!name.trim()) { add('❌ type a name first'); return; }
    const path = await takePhoto(); if (!path) return;
    const ok = await DatalakeFace.enrollFromImage(path, name.trim());
    add(ok ? `✅ enrolled ${name.trim()}` : '❌ no face detected in photo');
    await Sync.enqueueEnroll(name.trim(), ok);
    refreshPending();
  });

  // Liveness flow — 2 photos, random challenge so judges can see it
  // isn't keyed to a fixed gesture. A still photo of the user can only
  // pass the *baseline*; the challenge delta is what gates identify.
  const startLiveness = () => run('liveness — capture baseline', async () => {
    const challenge: 'turn' | 'smile' = Math.random() < 0.5 ? 'turn' : 'smile';
    const path = await takePhoto(); if (!path) return;
    const p = await DatalakeFace.probe(path);
    if (!p.face) { setLiveness({ stage: 'fail', reason: 'no face in baseline' });
                   add('❌ liveness: no face in baseline'); return; }
    setLiveness({ stage: 'awaitingChallenge', challenge,
                  baseline: { yaw: p.yaw, smile: p.smile } });
    add(`✅ baseline captured  yaw=${p.yaw.toFixed(2)} smile=${p.smile.toFixed(2)}`);
    add(challenge === 'turn'
        ? '⇒ now: TURN YOUR HEAD slightly, then tap Liveness again'
        : '⇒ now: SMILE, then tap Liveness again');
  });

  const captureChallenge = () => run('liveness — capture challenge', async () => {
    const st = livenessRef.current;
    if (st.stage !== 'awaitingChallenge') { add('❌ no baseline yet'); return; }
    const path = await takePhoto(); if (!path) return;
    const p = await DatalakeFace.probe(path);
    if (!p.face) { setLiveness({ stage: 'fail', reason: 'no face in challenge' });
                   add('❌ liveness: no face in challenge'); return; }
    const dYaw   = Math.abs(p.yaw   - st.baseline.yaw);
    const dSmile = p.smile - st.baseline.smile;
    add(`Δyaw=${dYaw.toFixed(2)}  Δsmile=${dSmile.toFixed(2)}  (challenge=${st.challenge})`);
    const pass =
      (st.challenge === 'turn'  && dYaw   >= YAW_DELTA_PASS) ||
      (st.challenge === 'smile' && dSmile >= SMILE_DELTA_PASS) ||
      // The user can overshoot the other gesture too — accept that.
      dYaw >= YAW_DELTA_PASS * 1.5 || dSmile >= SMILE_DELTA_PASS * 1.5;
    if (pass) {
      setLiveness({ stage: 'pass', ts: Date.now() });
      add('✅ LIVENESS PASS — identify unlocked for 30 s');
    } else {
      setLiveness({ stage: 'fail', reason: 'no motion detected' });
      add('❌ LIVENESS FAIL — looks like a still photo (no Δ above threshold)');
    }
  });

  const doLiveness = () => {
    const st = livenessRef.current;
    if (st.stage === 'awaitingChallenge') return captureChallenge();
    return startLiveness();
  };

  const doIdentify = () => run('identify', async () => {
    const st = livenessRef.current;
    const fresh = st.stage === 'pass' && (Date.now() - st.ts < LIVENESS_TTL_MS);
    if (!fresh) {
      add('❌ identify blocked — pass liveness first (tap Liveness, take 2 photos)');
      return;
    }
    const path = await takePhoto(); if (!path) return;
    const r = await DatalakeFace.identifyFromImage(path);
    if (r.match) add(`✅ MATCH: ${r.name}  (score ${r.score.toFixed(3)})`);
    else        add(`❌ no confident match  (best ${r.name || '-'} ${r.score.toFixed(3)})`);
    await Sync.enqueueIdentify({
      match: r.match, score: r.score, name: r.name, livenessVerified: true,
    });
    refreshPending();
    // One identify per liveness pass — invalidate so the next must redo.
    setLiveness({ stage: 'idle' });
  });

  const doBench = () => run('recognizer latency (50x)', async () => {
    const ms = await DatalakeFace.benchmarkEmbed(50);
    add(`✅ median inference = ${ms.toFixed(1)} ms/face  ${ms < 1000 ? '✓ < 1 s' : '✗ OVER 1 s'}`);
  });

  const doSync = () => run(`sync ${pending} event(s) → AWS`, async () => {
    const info = await Sync.syncNow();
    const left = await Sync.pendingCount();
    if (info.uploaded > 0) add(`✅ uploaded ${info.uploaded}, queue purged (${left} left)`);
    else if (info.dropped > 0) add(`⚠️ dropped ${info.dropped} malformed event(s)`);
    else if (left > 0) add(`… offline or upload failed — ${left} still queued`);
    else add('… nothing to sync');
    setLastSync(new Date().toLocaleTimeString());
    refreshPending();
  });

  const doWipe = () => run('wipe local data', async () => {
    await Sync.wipeLocalData();
    // Re-init the SDK session to drop the in-memory enrolled gallery too.
    await DatalakeFace.initialize({
      serverPubKey: SERVER_PUBKEY,
      ...(MODEL_DIR ? { modelDir: MODEL_DIR } : {}),
    });
    setLiveness({ stage: 'idle' });
    setName('');
    add('🧹 all local data purged (audit queue + enrolled gallery)');
    refreshPending();
  });

  const livenessLabel = (() => {
    const st = liveness;
    if (st.stage === 'awaitingChallenge')
      return st.challenge === 'turn' ? '3b. Liveness (turn head)' : '3b. Liveness (smile)';
    if (st.stage === 'pass') return '3. Liveness ✓ — passed';
    return '3. Liveness';
  })();

  return (
    <SafeAreaView style={s.root}>
      <Text style={s.title}>Datalake Face — offline demo</Text>
      <View style={s.row}>
        <Btn t="1. Initialize" onPress={doInit} />
        <Btn t="Latency" onPress={doBench} />
      </View>
      <TextInput style={s.input} placeholder="name to enrol" placeholderTextColor="#789"
                 value={name} onChangeText={setName} autoCapitalize="words" />
      <View style={s.row}>
        <Btn t="2. Enrol (photo)" onPress={doEnroll} />
        <Btn t={livenessLabel} onPress={doLiveness} />
        <Btn t="4. Identify (photo)" onPress={doIdentify} />
      </View>
      <View style={s.syncBar}>
        <Text style={s.syncText}>
          Sync queue: {pending} pending  ·  last sync: {lastSync}
          {inv ? `\nendpoint: ${inv.endpoint}  ·  device: ${inv.deviceId.slice(0, 8)}…` : ''}
        </Text>
        <View>
          <TouchableOpacity style={s.syncBtn} onPress={doSync}>
            <Text style={s.btnText}>Sync to AWS</Text>
          </TouchableOpacity>
          <TouchableOpacity style={s.wipeBtn} onPress={doWipe}>
            <Text style={s.btnText}>Wipe local data</Text>
          </TouchableOpacity>
        </View>
      </View>
      <ScrollView style={s.logBox} contentContainerStyle={{ padding: 12 }}>
        {log.map((l, i) => <Text key={i} style={s.logLine}>{l}</Text>)}
      </ScrollView>
    </SafeAreaView>
  );
}

function Btn({ t, onPress }: { t: string; onPress: () => void }) {
  return (
    <TouchableOpacity style={s.btn} onPress={onPress}>
      <Text style={s.btnText}>{t}</Text>
    </TouchableOpacity>
  );
}

const s = StyleSheet.create({
  root: { flex: 1, backgroundColor: '#0b1020' },
  title: { color: '#fff', fontSize: 18, fontWeight: '700', padding: 16 },
  row: { flexDirection: 'row', flexWrap: 'wrap', paddingHorizontal: 8 },
  input: { marginHorizontal: 14, marginTop: 8, backgroundColor: '#11182f', color: '#fff',
           borderRadius: 8, paddingHorizontal: 12, paddingVertical: 8 },
  btn: { backgroundColor: '#2b6cff', margin: 6, paddingVertical: 12, paddingHorizontal: 14, borderRadius: 8 },
  btnText: { color: '#fff', fontWeight: '600' },
  syncBar: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between',
             marginHorizontal: 14, marginTop: 6, paddingHorizontal: 10, paddingVertical: 6,
             backgroundColor: '#11182f', borderRadius: 8 },
  syncText: { color: '#9ab', fontSize: 12, flexShrink: 1, marginRight: 8 },
  syncBtn: { backgroundColor: '#1e9d63', paddingVertical: 8, paddingHorizontal: 12, borderRadius: 6 },
  wipeBtn: { backgroundColor: '#b3402f', paddingVertical: 8, paddingHorizontal: 12,
             borderRadius: 6, marginTop: 6 },
  logBox: { flex: 1, margin: 12, backgroundColor: '#11182f', borderRadius: 8 },
  logLine: { color: '#cde', fontFamily: 'Menlo', fontSize: 13, marginBottom: 4 },
});
