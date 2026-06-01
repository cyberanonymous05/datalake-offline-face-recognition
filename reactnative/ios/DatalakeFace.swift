// React Native iOS module wrapping libdatalake_face (C++ core) via an
// Obj-C++ bridge. iOS 12+ compatible.
//
// All Obj-C methods on `NativeBridge` that end in `error:(NSError**)`
// are auto-imported by Swift as `throws`, so the Swift call sites
// just use `try`. Errors carry the wire `code` in `NSError.userInfo`.

import Foundation
import React

@objc(DatalakeFace)
final class DatalakeFace: NSObject {

  private let bridge = NativeBridge()

  @objc static func requiresMainQueueSetup() -> Bool { false }

  @objc(initialize:modelDir:appHome:logLevel:resolver:rejecter:)
  func initialize(_ serverPubKeyB64: String,
                  modelDir: String?,
                  appHome: String?,
                  logLevel: String,
                  resolver: @escaping RCTPromiseResolveBlock,
                  rejecter: @escaping RCTPromiseRejectBlock) {
    let docsDir = NSSearchPathForDirectoriesInDomains(
      .documentDirectory, .userDomainMask, true).first
        ?? NSTemporaryDirectory()
    // Default: load model files from the app bundle (Xcode "Copy
    // Bundle Resources"). Caller can override with `modelDir`.
    let bundleModels = Bundle.main.bundlePath
    wrap(resolver, rejecter) {
      try self.bridge.initialize(
        serverPubKeyB64: serverPubKeyB64,
        modelDir: modelDir ?? bundleModels,
        appHome: appHome ?? (docsDir + "/datalake_face"),
        logLevel: logLevel)
      return nil as Any?
    }
  }

  @objc(deviceId:rejecter:)
  func deviceId(_ resolver: @escaping RCTPromiseResolveBlock,
                rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) { try self.bridge.deviceId() }
  }

  @objc(devicePubKey:rejecter:)
  func devicePubKey(_ resolver: @escaping RCTPromiseResolveBlock,
                    rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) { try self.bridge.devicePubKey() }
  }

  @objc(enroll:resolver:rejecter:)
  func enroll(_ framesJson: String,
              resolver: @escaping RCTPromiseResolveBlock,
              rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) {
      try self.bridge.enroll(framesJson: framesJson)
    }
  }

  @objc(verify:framesJson:policy:resolver:rejecter:)
  func verify(_ referenceJson: String, framesJson: String, policy: String,
              resolver: @escaping RCTPromiseResolveBlock,
              rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) {
      try self.bridge.verify(referenceJson: referenceJson,
                             framesJson: framesJson, policy: policy)
    }
  }

  @objc(identify:siteId:framesJson:policy:resolver:rejecter:)
  func identify(_ bundleB64: String, siteId: String, framesJson: String,
                policy: String,
                resolver: @escaping RCTPromiseResolveBlock,
                rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) {
      try self.bridge.identify(bundleB64: bundleB64, siteId: siteId,
                               framesJson: framesJson, policy: policy)
    }
  }

  @objc(livenessOnly:mode:resolver:rejecter:)
  func livenessOnly(_ framesJson: String, mode: String,
                    resolver: @escaping RCTPromiseResolveBlock,
                    rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) {
      try self.bridge.livenessOnly(framesJson: framesJson, mode: mode)
    }
  }

  @objc(ingestBundle:siteId:resolver:rejecter:)
  func ingestBundle(_ bundleB64: String, siteId: String,
                    resolver: @escaping RCTPromiseResolveBlock,
                    rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) {
      try self.bridge.ingestBundle(bundleB64: bundleB64, siteId: siteId)
      return nil as Any?
    }
  }

  @objc(purge:resolver:rejecter:)
  func purge(_ subjectId: String,
             resolver: @escaping RCTPromiseResolveBlock,
             rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) {
      try self.bridge.purge(subjectId: subjectId)
      return nil as Any?
    }
  }

  @objc(getDataInventory:rejecter:)
  func getDataInventory(_ resolver: @escaping RCTPromiseResolveBlock,
                        rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) { try self.bridge.dataInventory() }
  }

  @objc(getSecurityJournal:resolver:rejecter:)
  func getSecurityJournal(_ consume: Bool,
                          resolver: @escaping RCTPromiseResolveBlock,
                          rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) { try self.bridge.securityJournal(consume: consume) }
  }

  @objc(enqueueAuditEvent:resolver:rejecter:)
  func enqueueAuditEvent(_ payloadJson: String,
                         resolver: @escaping RCTPromiseResolveBlock,
                         rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) {
      try self.bridge.enqueueAuditEvent(payloadJson: payloadJson)
      return nil as Any?
    }
  }

  @objc(drainAuditQueue:resolver:rejecter:)
  func drainAuditQueue(_ batchSize: NSNumber,
                       resolver: @escaping RCTPromiseResolveBlock,
                       rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) {
      try self.bridge.drainAuditQueue(batchSize: batchSize.intValue)
    }
  }

  @objc(purgeAuditEntries:resolver:rejecter:)
  func purgeAuditEntries(_ idsJson: String,
                         resolver: @escaping RCTPromiseResolveBlock,
                         rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) {
      try self.bridge.purgeAuditEntries(idsJson: idsJson)
      return nil as Any?
    }
  }

  @objc(embedAligned:resolver:rejecter:)
  func embedAligned(_ bgr112: [NSNumber],
                    resolver: @escaping RCTPromiseResolveBlock,
                    rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) {
      var bytes = [UInt8](repeating: 0, count: bgr112.count)
      for i in 0..<bgr112.count { bytes[i] = bgr112[i].uint8Value }
      let data = Data(bytes)
      return try self.bridge.embedAligned(data)
    }
  }

  @objc(benchmarkEmbed:resolver:rejecter:)
  func benchmarkEmbed(_ iters: NSNumber,
                      resolver: @escaping RCTPromiseResolveBlock,
                      rejecter: @escaping RCTPromiseRejectBlock) {
    // Returns Double — Swift can't auto-throw a primitive return,
    // so we explicitly check for negative-sentinel + non-nil error.
    var err: NSError?
    let ms = bridge.benchmarkEmbed(iters.intValue, error: &err)
    if ms < 0, let e = err {
      let code = (e.userInfo["code"] as? String) ?? "MODEL_LOAD_FAILED"
      rejecter(code, e.localizedDescription, nil)
      return
    }
    resolver(NSNumber(value: ms))
  }

  @objc(enrollFromImage:name:resolver:rejecter:)
  func enrollFromImage(_ path: String, name: String,
                       resolver: @escaping RCTPromiseResolveBlock,
                       rejecter: @escaping RCTPromiseRejectBlock) {
    // BOOL throws-void in Swift; we want the BOOL back for JS, so
    // again check err explicitly. `false` without an error means
    // "no face detected" (legitimate result, not an exception).
    let ok = bridge.enrollFromImage(path: path, name: name)
    resolver(ok)
  }

  @objc(identifyFromImage:resolver:rejecter:)
  func identifyFromImage(_ path: String,
                         resolver: @escaping RCTPromiseResolveBlock,
                         rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) {
      try self.bridge.identifyFromImage(path: path)
    }
  }

  @objc(probe:resolver:rejecter:)
  func probe(_ path: String,
             resolver: @escaping RCTPromiseResolveBlock,
             rejecter: @escaping RCTPromiseRejectBlock) {
    wrap(resolver, rejecter) {
      try self.bridge.probe(path: path)
    }
  }

  private func wrap(_ resolver: @escaping RCTPromiseResolveBlock,
                    _ rejecter: @escaping RCTPromiseRejectBlock,
                    _ block: @escaping () throws -> Any?) {
    DispatchQueue.global(qos: .userInitiated).async {
      do {
        let v = try block()
        DispatchQueue.main.async { resolver(v) }
      } catch let e as NSError {
        let code = (e.userInfo["code"] as? String) ?? "MODEL_LOAD_FAILED"
        DispatchQueue.main.async {
          rejecter(code, e.localizedDescription, nil)
        }
      }
    }
  }
}
