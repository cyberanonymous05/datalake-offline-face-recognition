package `in`.gov.nhai.datalake_face

import com.facebook.react.ReactPackage
import com.facebook.react.bridge.NativeModule
import com.facebook.react.bridge.ReactApplicationContext
import com.facebook.react.uimanager.ViewManager

class DatalakeFacePackage : ReactPackage {
    override fun createNativeModules(reactContext: ReactApplicationContext)
            : List<NativeModule> = listOf(DatalakeFaceModule(reactContext))

    override fun createViewManagers(reactContext: ReactApplicationContext)
            : List<ViewManager<*, *>> = emptyList()
}
