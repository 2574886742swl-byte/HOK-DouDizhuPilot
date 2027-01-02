package com.ddz.helper

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Path
import android.os.Handler
import android.content.Context
import android.os.Build
import android.os.Looper
import android.util.DisplayMetrics
import android.view.WindowManager
import android.view.accessibility.AccessibilityEvent
import kotlin.math.max
import kotlin.math.min
import kotlin.random.Random

class AutoTapAccessibilityService : AccessibilityService() {
    companion object {
        @Volatile
        var instance: AutoTapAccessibilityService? = null
            private set

        fun isEnabled(): Boolean = instance != null
    }

    private val handler = Handler(Looper.getMainLooper())

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
    }

    @Volatile var foreground = ""
        private set
    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        val pkg = event?.packageName?.toString() ?: return
        if (pkg != packageName || event.className?.toString() == MainActivity::class.java.name) foreground = pkg
    }

    override fun onInterrupt() {}

    override fun onDestroy() {
        instance = null
        super.onDestroy()
    }

    /** 按横屏归一化坐标 (rx, ry) 模拟单次点击 */
    data class Tap(val ok: Boolean, val x: Float, val y: Float, val status: String)

    // 仅从采集线程调用。回调由主线程处理，不预排后续手势。
    fun tapNorm(rx: Float, ry: Float, jitterPx: Int = 3): Tap {
        check(Looper.myLooper() != Looper.getMainLooper())
        if (foreground.isNotEmpty() && foreground != "com.tencent.tmgp.sgame")
            return Tap(false,0f,0f,"background")
        val (physW, physH) = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val b = (getSystemService(Context.WINDOW_SERVICE) as WindowManager).maximumWindowMetrics.bounds
            b.width() to b.height()
        } else {
            val rdm = DisplayMetrics()
            @Suppress("DEPRECATION")
            (getSystemService(Context.WINDOW_SERVICE) as WindowManager).defaultDisplay.getRealMetrics(rdm)
            rdm.widthPixels to rdm.heightPixels
        }
        val w = max(physW, physH)
        val h = min(physW, physH)
        val tx = (rx * w + Random.nextInt(-jitterPx, jitterPx + 1)).coerceIn(2f, (w - 2).toFloat())
        val ty = (ry * h + Random.nextInt(-jitterPx, jitterPx + 1)).coerceIn(2f, (h - 2).toFloat())

        val path = Path().apply { moveTo(tx, ty) }
        val stroke = GestureDescription.StrokeDescription(path, 0L, 45L)
        val gesture = GestureDescription.Builder().addStroke(stroke).build()
        val done = java.util.concurrent.CountDownLatch(1)
        var status = "timeout"
        try {
            if (!dispatchGesture(gesture, object : GestureResultCallback() {
                override fun onCompleted(gestureDescription: GestureDescription?) {
                    status = "completed"
                    done.countDown()
                }
                override fun onCancelled(gestureDescription: GestureDescription?) {
                    status = "cancelled"
                    done.countDown()
                }
            }, handler)) return Tap(false,tx,ty,"rejected")
            if (!done.await(1500, java.util.concurrent.TimeUnit.MILLISECONDS)) return Tap(false,tx,ty,"timeout")
        } catch (e: Exception) {
            return Tap(false,tx,ty,e.javaClass.simpleName)
        }
        return Tap(status == "completed",tx,ty,status)
    }

    fun back() = performGlobalAction(GLOBAL_ACTION_BACK)
    fun goHome() = performGlobalAction(GLOBAL_ACTION_HOME)
}
