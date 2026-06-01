// Obj-C interface that the Swift module imports through the
// auto-generated umbrella header (DEFINES_MODULE=YES). Mirrors the
// Kotlin JNI externs in DatalakeFaceModule.kt so every Swift call
// goes to the same C++ static library the Android plugin builds.
//
// NS_SWIFT_NAME pins the Swift import name for each Obj-C method, so
// the Swift wrapper doesn't depend on the compiler's heuristic
// renaming (which differs between Xcode versions).

#import <Foundation/Foundation.h>

NS_ASSUME_NONNULL_BEGIN

@interface NativeBridge : NSObject

- (instancetype)init;

- (BOOL)initializeWithServerPubKeyB64:(NSString *)serverPubKeyB64
                             modelDir:(NSString *)modelDir
                              appHome:(NSString *)appHome
                             logLevel:(NSString *)logLevel
                                error:(NSError * _Nullable * _Nullable)error
NS_SWIFT_NAME(initialize(serverPubKeyB64:modelDir:appHome:logLevel:));

- (nullable NSString *)deviceIdWithError:(NSError **)error
NS_SWIFT_NAME(deviceId());

- (nullable NSString *)devicePubKeyWithError:(NSError **)error
NS_SWIFT_NAME(devicePubKey());

- (nullable NSString *)enrollFramesJson:(NSString *)framesJson
                                  error:(NSError **)error
NS_SWIFT_NAME(enroll(framesJson:));

- (nullable NSString *)verifyReferenceJson:(NSString *)referenceJson
                                framesJson:(NSString *)framesJson
                                    policy:(NSString *)policy
                                     error:(NSError **)error
NS_SWIFT_NAME(verify(referenceJson:framesJson:policy:));

- (nullable NSString *)identifyBundleB64:(NSString *)bundleB64
                                  siteId:(NSString *)siteId
                              framesJson:(NSString *)framesJson
                                  policy:(NSString *)policy
                                   error:(NSError **)error
NS_SWIFT_NAME(identify(bundleB64:siteId:framesJson:policy:));

- (nullable NSString *)livenessOnlyFramesJson:(NSString *)framesJson
                                         mode:(NSString *)mode
                                        error:(NSError **)error
NS_SWIFT_NAME(livenessOnly(framesJson:mode:));

- (BOOL)ingestBundleBundleB64:(NSString *)bundleB64
                       siteId:(NSString *)siteId
                        error:(NSError **)error
NS_SWIFT_NAME(ingestBundle(bundleB64:siteId:));

- (BOOL)purgeSubjectId:(NSString *)subjectId
                 error:(NSError **)error
NS_SWIFT_NAME(purge(subjectId:));

- (nullable NSString *)dataInventoryWithError:(NSError **)error
NS_SWIFT_NAME(dataInventory());

- (nullable NSString *)securityJournalConsume:(BOOL)consume
                                        error:(NSError **)error
NS_SWIFT_NAME(securityJournal(consume:));

- (BOOL)enqueueAuditEventPayloadJson:(NSString *)payloadJson
                               error:(NSError **)error
NS_SWIFT_NAME(enqueueAuditEvent(payloadJson:));

- (nullable NSString *)drainAuditQueueBatchSize:(NSInteger)batchSize
                                          error:(NSError **)error
NS_SWIFT_NAME(drainAuditQueue(batchSize:));

- (BOOL)purgeAuditEntriesIdsJson:(NSString *)idsJson
                           error:(NSError **)error
NS_SWIFT_NAME(purgeAuditEntries(idsJson:));

- (nullable NSArray<NSNumber *> *)embedAligned:(NSData *)bgr112
                                         error:(NSError **)error
NS_SWIFT_NAME(embedAligned(_:));

// double-returning method — Swift can't auto-throw a primitive return,
// so the Swift wrapper checks the NSError out-param explicitly. Call:
//   bridge.benchmarkEmbed(N, error: &err)
- (double)benchmarkEmbed:(NSInteger)iters
                   error:(NSError **)error;

// BOOL return only — no NSError out-param, so Swift gets a plain Bool
// (not throws). "false" means "no face detected in the photo"; real
// errors (no pipeline loaded) are logged + return false here too,
// since the camera flow can't recover from them anyway.
- (BOOL)enrollFromImagePath:(NSString *)path
                       name:(NSString *)name
NS_SWIFT_NAME(enrollFromImage(path:name:));

- (nullable NSString *)identifyFromImagePath:(NSString *)path
                                       error:(NSError **)error
NS_SWIFT_NAME(identifyFromImage(path:));

// Single-frame liveness probe: returns JSON
// {face,x,y,w,h,yaw,smile,iod}. The JS layer takes two such readings
// and accepts if the head-pose / smile delta exceeds an active
// challenge threshold. Uses YuNet landmarks at no extra inference cost.
- (nullable NSString *)probePath:(NSString *)path
                           error:(NSError **)error
NS_SWIFT_NAME(probe(path:));

@end

NS_ASSUME_NONNULL_END
