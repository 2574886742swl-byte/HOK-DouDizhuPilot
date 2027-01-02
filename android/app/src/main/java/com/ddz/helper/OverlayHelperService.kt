package com.ddz.helper

import android.app.*
import android.content.Context
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.drawable.GradientDrawable
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.*
import android.text.TextUtils
import android.util.DisplayMetrics
import android.view.Gravity
import android.view.View
import android.view.MotionEvent
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import kotlin.concurrent.thread
import kotlin.math.max
import kotlin.math.min

class OverlayHelperService : Service() {
    companion object {
        const val EXTRA_CODE = "result_code"
        const val EXTRA_DATA = "result_data"
        const val PREFS_NAME = "ddz_helper_prefs"
        const val ACTION_STOP_AFTER_GAME = "com.ddz.helper.ACTION_STOP_AFTER_GAME"
        const val ACTION_STOP_NOW = "com.ddz.helper.ACTION_STOP_NOW"
    }

    private lateinit var wm: WindowManager
    private var overlayView: LinearLayout? = null
    private lateinit var tvTitle: TextView
    private lateinit var tvRecommend: TextView
    private lateinit var tvSub: TextView
    private lateinit var btnAutoToggle: Button
    private var btnStopAfter: Button? = null
    @Volatile private var stopAfterThisGame = false

    private var projection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private lateinit var vision: ScreenVision
    private lateinit var engine: DouZeroEngine

    // 可配置开关（与主界面 SharedPreferences 同步）
    @Volatile private var showOverlay = true
    @Volatile private var autoClick = false
    @Volatile private var allowBid = true
    @Volatile private var noDouble = true
    @Volatile private var autoPassOnly = true
    @Volatile private var endgameSearch = true
    @Volatile private var modelMode = "wp"
    @Volatile private var pollIntervalMs = 250L
    @Volatile private var tapDelayMs = 160L
    @Volatile private var bidCallThresh = -0.16f
    @Volatile private var bidGrabThresh = 0.00f
    @Volatile private var resnetWeight = 0.90f
    @Volatile private var autoContinue = true
    @Volatile private var freezeWatchdogSec = 180
    @Volatile private var restEveryMin = 0
    @Volatile private var restDurationMin = 15
    private lateinit var statsStore: MatchStatsStore

    @Volatile private var running = false
    @Volatile private var sessionToken = 0
    private var engineReady = false
    private val mainHandler = Handler(Looper.getMainLooper())
    private val prefListener = android.content.SharedPreferences.OnSharedPreferenceChangeListener { _, _ ->
        loadPrefs()
        mainHandler.post {
            if (overlayView != null) {
                tvTitle.text = "${if (vision.hasYolo()) "YOLO·" else ""}${engine.engineLabel()} ${engine.loadedCount()}/3"
                btnAutoToggle.text = if (autoClick) "自动:开" else "自动:关"
                btnAutoToggle.background = pillBg(if (autoClick) 0xFF10B981.toInt() else 0xFF475569.toInt(), 6)
            }
            overlayView?.visibility = if (showOverlay) View.VISIBLE else View.GONE
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    private fun releaseCaptureResources() {
        running = false
        try { virtualDisplay?.release() } catch (_: Exception) {}
        virtualDisplay = null
        try { imageReader?.close() } catch (_: Exception) {}
        imageReader = null
        try { projection?.stop() } catch (_: Exception) {}
        projection = null
        overlayView?.let { v ->
            mainHandler.post { try { (getSystemService(Context.WINDOW_SERVICE) as WindowManager).removeView(v) } catch (_: Exception) {} }
        }
        overlayView = null
        if (engineReady) {
            try { engine.close() } catch (_: Exception) {}
            try { vision.close() } catch (_: Exception) {}
            engineReady = false
        }
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP_AFTER_GAME -> {
                stopAfterThisGame = !stopAfterThisGame
                startForegroundNotification()
                refreshStopAfterButton()
                updateUI(
                    if (stopAfterThisGame) "已预约：打完本局停" else "已取消打完停",
                    if (stopAfterThisGame) "本局结束后自动停止挂机" else "恢复连续自动对局",
                    ""
                )
                return START_NOT_STICKY
            }
            ACTION_STOP_NOW -> {
                stopAfterThisGame = false
                releaseCaptureResources()
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
                return START_NOT_STICKY
            }
        }
        stopAfterThisGame = false
        startForegroundNotification()
        // 递增会话令牌并先彻底清理旧录屏/旧悬浮窗，防止旧 MediaProjection.onStop() 误杀新会话
        val myToken = ++sessionToken
        releaseCaptureResources()

        getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).registerOnSharedPreferenceChangeListener(prefListener)
        loadPrefs()
        statsStore = MatchStatsStore(this)
        vision = ScreenVision(this)
        engine = DouZeroEngine(this, modelMode)
        engine.activeMode = modelMode
        engine.resnetWeight = resnetWeight
        engineReady = true
        if (showOverlay) setupOverlay()

        val code = intent?.getIntExtra(EXTRA_CODE, Activity.RESULT_CANCELED) ?: Activity.RESULT_CANCELED
        val data = intent?.getParcelableExtra<Intent>(EXTRA_DATA)
        if (code == Activity.RESULT_OK && data != null) {
            try {
                val mgr = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
                projection = mgr.getMediaProjection(code, data)
                projection?.registerCallback(object : MediaProjection.Callback() {
                    override fun onStop() {
                        if (myToken == sessionToken) {
                            running = false
                            updateUI("录屏已停止", "请返回助手重新启动", "")
                        }
                    }
                }, mainHandler)
                startCaptureLoop(myToken)
            } catch (e: Exception) {
                updateUI("启动截屏失败", "${e.javaClass.simpleName}: ${e.message}", "")
            }
        }
        return START_NOT_STICKY
    }

    private fun loadPrefs() {
        val sp = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        showOverlay = sp.getBoolean("show_overlay", true)
        autoClick = sp.getBoolean("auto_click", false)
        allowBid = sp.getBoolean("allow_bid", true)
        noDouble = sp.getBoolean("no_double", true)
        autoPassOnly = sp.getBoolean("auto_pass_only", true)
        endgameSearch = sp.getBoolean("endgame_search", true)
        modelMode = sp.getString("model_mode", "wp") ?: "wp"
        if (engineReady) engine.ensureModeLoaded(modelMode)
        pollIntervalMs = sp.getLong("poll_interval_ms", 250L).coerceIn(100L, 2000L)
        tapDelayMs = sp.getLong("tap_delay_ms", 160L).coerceIn(80L, 400L)
        bidCallThresh = sp.getFloat("bid_call_thresh", -0.16f).coerceIn(-0.50f, 0.50f)
        bidGrabThresh = sp.getFloat("bid_grab_thresh", 0.00f).coerceIn(-0.40f, 0.60f)
        resnetWeight = sp.getFloat("resnet_weight", 0.90f).coerceIn(0.00f, 1.00f)
        if (engineReady) engine.resnetWeight = resnetWeight
        autoContinue = sp.getBoolean("auto_continue", true)
        freezeWatchdogSec = sp.getInt("freeze_watchdog_sec", 180).coerceIn(0, 1800)
        restEveryMin = sp.getInt("rest_every_min", 0).coerceIn(0, 600)
        restDurationMin = sp.getInt("rest_duration_min", 15).coerceIn(1, 180)
    }

    private fun refreshStopAfterButton() {
        mainHandler.post {
            btnStopAfter?.let { b ->
                b.text = if (stopAfterThisGame) "完停" else "停"
                b.background = pillBg(if (stopAfterThisGame) 0xFFF59E0B.toInt() else 0xFF475569.toInt(), 6)
            }
        }
    }

    private fun buildNotification(title: String, text: String): Notification {
        val channelId = "ddz_helper_channel"
        val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
        nm.createNotificationChannel(NotificationChannel(channelId, "HokDDZHelper 悬浮窗", NotificationManager.IMPORTANCE_LOW))
        val piFlags = PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE
        val piAfter = PendingIntent.getService(
            this, 201, Intent(this, OverlayHelperService::class.java).setAction(ACTION_STOP_AFTER_GAME), piFlags
        )
        val piNow = PendingIntent.getService(
            this, 202, Intent(this, OverlayHelperService::class.java).setAction(ACTION_STOP_NOW), piFlags
        )
        val afterLabel = if (stopAfterThisGame) "取消打完停" else "打完这把停"
        return Notification.Builder(this, channelId)
            .setContentTitle(title)
            .setContentText(text)
            .setSmallIcon(android.R.drawable.ic_menu_compass)
            .setOnlyAlertOnce(true)
            .addAction(Notification.Action.Builder(null, afterLabel, piAfter).build())
            .addAction(Notification.Action.Builder(null, "立即停止", piNow).build())
            .build()
    }

    private fun startForegroundNotification() {
        val title = if (stopAfterThisGame) "HokDDZHelper · 打完本局停" else "HokDDZHelper 运行中"
        val msg = if (stopAfterThisGame) "已预约：打完本局自动停（不会续局）" else "下拉可一键「打完这把停」或「立即停止」"
        startForeground(101, buildNotification(title, msg))
    }

    private fun pillBg(color: Int, radiusDp: Int = 6, strokeColor: Int = Color.TRANSPARENT): GradientDrawable {
        val density = resources.displayMetrics.density
        return GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = radiusDp * density
            setColor(color)
            if (strokeColor != Color.TRANSPARENT) setStroke((1 * density).toInt().coerceAtLeast(1), strokeColor)
        }
    }

    private fun setupOverlay() {
        wm = getSystemService(Context.WINDOW_SERVICE) as WindowManager
        val sp = getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE)
        val density = resources.displayMetrics.density
        val fixedW = (155 * density).toInt()


        val box = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = pillBg(0xDD0F172A.toInt(), 10, 0xFF475569.toInt())
            setPadding((8 * density).toInt(), (4 * density).toInt(), (8 * density).toInt(), (4 * density).toInt())
        }
        val topRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        tvTitle = TextView(this).apply {
            text = "${engine.engineLabel()} ${engine.loadedCount()}/3"
            setTextColor(0xFF93C5FD.toInt())
            textSize = 10f
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        btnAutoToggle = Button(this).apply {
            text = if (autoClick) "自动:开" else "自动:关"
            setTextColor(Color.WHITE)
            textSize = 9.5f
            isAllCaps = false
            background = pillBg(if (autoClick) 0xFF10B981.toInt() else 0xFF475569.toInt(), 6)
            stateListAnimator = null
            setPadding((6 * density).toInt(), (2 * density).toInt(), (6 * density).toInt(), (2 * density).toInt())
            minHeight = 0; minimumHeight = 0; minWidth = 0; minimumWidth = 0
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                rightMargin = (4 * density).toInt()
            }
            setOnClickListener {
                autoClick = !autoClick
                text = if (autoClick) "自动:开" else "自动:关"
                background = pillBg(if (autoClick) 0xFF10B981.toInt() else 0xFF475569.toInt(), 6)
                sp.edit().putBoolean("auto_click", autoClick).apply()
                if (autoClick && !AutoTapAccessibilityService.isEnabled()) {
                    tvSub.text = "请先开启系统无障碍"
                }
            }
        }
        val btnHide = Button(this).apply {
            text = "隐"
            setTextColor(Color.WHITE)
            textSize = 9.5f
            isAllCaps = false
            background = pillBg(0xFF64748B.toInt(), 6)
            stateListAnimator = null
            setPadding((6 * density).toInt(), (2 * density).toInt(), (6 * density).toInt(), (2 * density).toInt())
            minHeight = 0; minimumHeight = 0; minWidth = 0; minimumWidth = 0
            setOnClickListener {
                overlayView?.let { try { if (::wm.isInitialized) wm.removeView(it) } catch (_: Exception) {} }
                overlayView = null
            }
        }
        val stopBtn = Button(this).apply {
            text = if (stopAfterThisGame) "完停" else "停"
            setTextColor(Color.WHITE)
            textSize = 9.5f
            isAllCaps = false
            background = pillBg(if (stopAfterThisGame) 0xFFF59E0B.toInt() else 0xFF475569.toInt(), 6)
            stateListAnimator = null
            setPadding((5 * density).toInt(), (2 * density).toInt(), (5 * density).toInt(), (2 * density).toInt())
            minHeight = 0; minimumHeight = 0; minWidth = 0; minimumWidth = 0
            layoutParams = LinearLayout.LayoutParams(LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT).apply {
                rightMargin = (4 * density).toInt()
            }
            setOnClickListener {
                stopAfterThisGame = !stopAfterThisGame
                startForegroundNotification()
                refreshStopAfterButton()
                tvSub.text = if (stopAfterThisGame) "已预约：打完本局自动停" else "已取消打完停"
            }
        }
        btnStopAfter = stopBtn
        topRow.addView(tvTitle)
        topRow.addView(btnAutoToggle)
        topRow.addView(stopBtn)
        topRow.addView(btnHide)

        tvRecommend = TextView(this).apply {
            text = "等待横屏游戏..."
            setTextColor(0xFF6EE7B7.toInt())
            textSize = 12.5f
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        tvSub = TextView(this).apply {
            text = ""
            setTextColor(0xFFFDE68A.toInt())
            textSize = 9f
            maxLines = 1
            ellipsize = TextUtils.TruncateAt.END
        }
        box.addView(topRow)
        box.addView(tvRecommend)
        box.addView(tvSub)

        // 固定宽度 155dp + 停靠右上角，绝不会向左撑开遮挡顶部记牌器
        val params = WindowManager.LayoutParams(
            fixedW,
            WindowManager.LayoutParams.WRAP_CONTENT,
            WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY,
            WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE,
            PixelFormat.TRANSLUCENT
        ).apply {
            gravity = Gravity.TOP or Gravity.END
            x = sp.getInt("overlay_x", 12)
            y = sp.getInt("overlay_y", 4)
        }

        var ix = 0; var iy = 0; var tx = 0f; var ty = 0f
        box.setOnTouchListener { _, ev ->
            when (ev.action) {
                MotionEvent.ACTION_DOWN -> { ix = params.x; iy = params.y; tx = ev.rawX; ty = ev.rawY; true }
                MotionEvent.ACTION_MOVE -> {
                    // Gravity.END 时 x 是距右边缘的距离，因此向右拖减小 x、向左拖增大 x
                    params.x = (ix - (ev.rawX - tx).toInt()).coerceAtLeast(0)
                    params.y = (iy + (ev.rawY - ty).toInt()).coerceAtLeast(0)
                    wm.updateViewLayout(box, params); true
                }
                MotionEvent.ACTION_UP -> {
                    sp.edit().putInt("overlay_x", params.x).putInt("overlay_y", params.y).apply()
                    true
                }
                else -> false
            }
        }
        overlayView = box
        wm.addView(box, params)
    }

    private fun acquireFrame(targetW: Int, targetH: Int): Bitmap? {
        val img = imageReader?.acquireLatestImage() ?: return null
        img.use {
            val plane = img.planes[0]
            val width = plane.rowStride / plane.pixelStride
            val raw = Bitmap.createBitmap(width,targetH,Bitmap.Config.ARGB_8888)
            raw.copyPixelsFromBuffer(plane.buffer)
            if (width == targetW) return raw
            return Bitmap.createBitmap(raw,0,0,targetW,targetH).also { raw.recycle() }
        }
    }

    private fun active(token: Int) = running && sessionToken == token

    private fun verifyPlay(token: Int, bmp: Bitmap, move: Move, detected: List<DetectedCard>,
                           lead: Boolean, forced: Boolean = false): Verification {
        val fail = Verification.FAILED
        val tapper = AutoTapAccessibilityService.instance ?: return fail
        val hand = detected.map { it.rank }
        val remain = CardRules.removeCards(hand,move.cards)
        if (remain.size != hand.size-move.cards.size) return fail
        val mustPass = move.type=="pass"
        fun tap(x: Float,y: Float) = active(token) && autoClick &&
            (!forced || autoPassOnly) && tapper.tapNorm(x,y).ok
        fun button(roi: Roi): Boolean {
            val r = Layout.adaptRoi(roi,bmp.width,bmp.height)
            return tap((r.x1+r.x2)/2,(r.y1+r.y2)/2)
        }
        fun read(): Bitmap? {
            repeat(5) {
                if (!active(token)) return null
                acquireFrame(bmp.width,bmp.height)?.let { img ->
                    vision.yolo.clearCache()
                    return img
                }
                Thread.sleep(70)
            }
            return null
        }
        fun play(img: Bitmap,cards: List<DetectedCard>): Boolean {
            val points=vision.computeRaisedFixPoints(img,cards,move.cards.groupingBy { it }.eachCount())
            for ((x,y) in points) {
                if (!tap(x,y)) return false
                Thread.sleep(tapDelayMs)
            }
            Thread.sleep(280)
            return button(if (lead) Layout.BTN_PLAY_LEAD else Layout.BTN_PLAY)
        }
        if (mustPass) {
            if (!button(if (forced) Layout.BTN_PLAY_LEAD else Layout.BTN_PASS_TAP)) return fail
        } else if (!play(bmp,detected)) return fail
        Thread.sleep(500)
        var corrected = false
        var absent = 0
        for (attempt in 0..3) {
            if (attempt > 0) Thread.sleep(200)
            val frame = read() ?: return fail
            try {
                val (mine,canPass) = vision.isMyTurn(frame)
                val passOnly = vision.isPassOnlyTurn(frame)
                if (mine || passOnly) {
                    val live = if (mustPass || passOnly) emptyList() else vision.recognizeHandCards(frame)
                    if (corrected && mine && !passOnly && GameChecks.same(hand,live.map { it.rank })) {
                        for ((x,y) in vision.computeRaisedFixPoints(frame,live,emptyMap())) {
                            if (!tap(x,y)) break
                            Thread.sleep(tapDelayMs)
                        }
                        return fail
                    }
                    if (GameChecks.selection(mine,passOnly,mustPass,corrected,
                            GameChecks.same(hand,live.map { it.rank }),canPass != lead) != Verification.RETRY) return fail
                    if (!play(frame,live)) return fail
                    corrected = true
                    Thread.sleep(500)
                    continue
                }
                if (forced && hand.isEmpty()) return Verification.CONFIRMED
                if (remain.isEmpty() && !vision.tableVisible(frame)) {
                    if (++absent >= 3) return Verification.PENDING_FINAL
                    continue
                }
                absent = 0
                if (GameChecks.same(vision.recognizeHand(frame),remain)) return Verification.CONFIRMED
            } finally { frame.recycle() }
        }
        return fail
    }

    private fun softRelaunchGame(token: Int): Boolean {
        if (!active(token) || !autoClick || !autoContinue) return false
        val launch = packageManager.getLaunchIntentForPackage("com.tencent.tmgp.sgame") ?: return false
        return runCatching {
            if (AutoTapAccessibilityService.instance?.goHome() != true) return false
            Thread.sleep(1800)
            if (!active(token) || !autoClick || !autoContinue) return false
            launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK or Intent.FLAG_ACTIVITY_RESET_TASK_IF_NEEDED)
            startActivity(launch)
            true
        }.getOrDefault(false)
    }
    private fun startCaptureLoop(myToken: Int) {
        val dm = resources.displayMetrics
        val (physW, physH) = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val b = (getSystemService(Context.WINDOW_SERVICE) as WindowManager).maximumWindowMetrics.bounds
            b.width() to b.height()
        } else {
            val rdm = DisplayMetrics()
            @Suppress("DEPRECATION")
            (getSystemService(Context.WINDOW_SERVICE) as WindowManager).defaultDisplay.getRealMetrics(rdm)
            rdm.widthPixels to rdm.heightPixels
        }
        val longSide = max(physW, physH)
        val shortSide = min(physW, physH)
        val targetW = 1280
        val targetH = (targetW.toFloat() * shortSide / longSide).toInt().coerceAtLeast(420)

        imageReader = ImageReader.newInstance(targetW, targetH, PixelFormat.RGBA_8888, 2)
        virtualDisplay = projection?.createVirtualDisplay(
            "DDZCapture", targetW, targetH, dm.densityDpi,
            DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
            imageReader!!.surface, null, null
        )

        running = true
        thread(isDaemon = true, name = "ddz-capture") {
            val tracker = GameStateTracker()
            val journal = GameJournal(applicationContext)
            val gate = NavigationGate()
            val clock = { android.os.SystemClock.elapsedRealtime() }
            var role: String? = null
            var playing = false
            var settled = false
            var phase = ""
            var attempts = 0
            var done = false
            var retryAt = 0L
            var lastSettle = 0L
            var lastQr = 0L
            var qrSeen = 0
            var lastAlert = 0L
            var freezeCount = 0
            var checkTime = 0L
            var motion = clock()
            var activity = motion
            var sessionStart = motion
            var restUntil = 0L
            var nextRecovery = 0L
            var recoveryCount = 0
            var sig: IntArray? = null
            var snapshot: Bitmap? = null
            var prevCounts: Pair<Int,Int>? = null
            var bombUntil = 0L
            var lastScan = 0L
            var badStage = ""
            var errors = 0
            var prevAuto=autoClick
            fun enter(id: String) {
                if (id == phase) return
                phase=id
                attempts=0
                retryAt=0
                done=false
                badStage=""
            }
            fun archive(reason: String) {
                if (!settled && (playing || journal.finalMove != null || journal.turns.isNotEmpty())) {
                    journal.finish(role,null,reason,tracker,modelMode)
                    settled=true
                }
            }
            fun reset(reason: String) {
                archive(reason)
                journal.reset()
                tracker.reset()
                role=null
                playing=false
                settled=false
                prevCounts=null
                bombUntil=0
                gate.reset()
            }
            fun progress(now: Long) {
                activity=now
                recoveryCount=0
                nextRecovery=0
                gate.reset()
            }
            fun stop() {
                stopAfterThisGame=false
                mainHandler.post {
                    if (myToken==sessionToken) {
                        releaseCaptureResources()
                        stopForeground(STOP_FOREGROUND_REMOVE)
                        stopSelf()
                    }
                }
            }
            fun navigate(id: String,point: Pair<Float,Float>): Boolean {
                if (!active(myToken) || !autoClick) return false
                val start=clock()
                val tap=AutoTapAccessibilityService.instance?.tapNorm(point.first,point.second)
                journal.click(id,point,tap,clock()-start)
                return tap?.ok == true
            }
            fun button(id: String,roi: Roi): Boolean {
                val r=Layout.adaptRoi(roi,targetW,targetH)
                return navigate(id,(r.x1+r.x2)/2 to (r.y1+r.y2)/2)
            }
            fun recover(reason: String,bmp: Bitmap,now: Long) {
                if (now < nextRecovery || !autoClick || !autoContinue) return
                if (reason!="freeze") journal.incident(reason,bmp,vision)
                reset(reason)
                enter("recovery")
                val ok=softRelaunchGame(myToken)
                journal.log("navigation",mapOf("event" to "relaunch","ok" to ok,"reason" to reason))
                nextRecovery=now+min(3,++recoveryCount)*600_000L
                motion=now
                activity=now
                updateUI("看门狗",if(ok) "已请求重新打开游戏" else "未能重新打开游戏，请手动检查","")
            }
            fun watchdog(bmp: Bitmap, now: Long): Boolean {
                if (now-checkTime < 2000) return false
                checkTime=now
                val cur=vision.frameSignature(bmp)
                val old=sig
                if (old==null || cur.indices.sumOf { kotlin.math.abs(cur[it]-old[it]) } >= 1.2*cur.size) {
                    motion=now
                    sig=cur
                    lastAlert=0
                    freezeCount=0
                }
                if (now < restUntil || now-lastQr < 5000) {
                    motion=now
                    activity=now
                    return false
                }
                if (autoClick && autoContinue && now-activity >= 1_500_000 && now>=nextRecovery) {
                    recover("idle",bmp,now)
                    return true
                }
                val threshold=freezeWatchdogSec*1000L
                if (threshold<=0 || now-motion<threshold ||
                    (lastAlert>0 && now-lastAlert<max(300000L,threshold))) return false
                lastAlert=now
                freezeCount++
                journal.incident("freeze$freezeCount",bmp,vision)
                updateUI("画面静止 ${(now-motion)/1000} 秒","已记录现场","")
                if (autoClick && autoContinue) {
                    if (freezeCount==1) {
                        navigate("wake",.5f to .04f)
                    } else if (freezeCount%2==0) recover("freeze",bmp,now)
                }
                return true
            }
            fun reject(reason: String,bmp: Bitmap) {
                if (badStage!=phase) {
                    badStage=phase
                    journal.hard(phase,bmp,vision)
                    journal.log("checks",mapOf("phase" to phase,"reason" to reason))
                }
                updateUI("校验拦截",reason,"不点击，等待新画面")
            }
            fun opening(bmp: Bitmap,now: Long,bid: Boolean) {
                val grab=bid && vision.detectBidType(bmp)=="grab"
                enter(if(!bid) "double" else if(grab) "grab" else "call")
                if (done || now<retryAt) return
                val hand=vision.recognizeHand(bmp)
                val detected=if (bid) null else vision.detectRole(bmp)
                val landlord=detected=="landlord"
                if (!GameChecks.opening(hand,landlord)) {
                    reject("$phase 检测到 ${hand.size} 张手牌或点数异常",bmp)
                    return
                }
                if (playing || settled || (bid && tracker.bidHand!=hand)) reset("新局")
                progress(now)
                val act: String
                val info: String
                if (bid) {
                    tracker.bidHand=hand
                    val (left,right)=vision.opponentBids(bmp)
                    tracker.updateBids(left,right)
                    val dec=engine.evaluateBidMC(hand,50,bidCallThresh,bidGrabThresh,grab) ?: return
                    journal.bidScore=dec.bidScore
                    act=dec.action
                    info=dec.reason
                } else {
                    val who=if (landlord) "landlord" else detected ?: return
                    role=who
                    val out=vision.recognizeTopCounter(bmp) ?: tracker.fallbackOutside(hand)
                    val bottom=tracker.resolveBottom(who,hand,vision.recognizeBottomCards(bmp))
                    val dec=engine.evaluateDoubleNN(hand,who,out,bottom)
                    act=if (noDouble || vision.isDoubleCardEmpty(bmp)) "不加倍" else dec?.action ?: "不加倍"
                    info=dec?.reason.orEmpty()
                }
                updateUI(if (bid) "叫抢地主" else "加倍阶段",act,info)
                if (!autoClick || (bid && !allowBid)) { done=true; return }
                val roi=if (act in listOf("叫地主","抢地主","加倍")) Layout.BTN_BID else Layout.BTN_NO_BID
                attempts++
                done=button(phase,roi) || attempts>=3
                retryAt=clock()+900
            }
            fun clampMonotonicOppCounts(
                obsL: Int?,
                obsR: Int?,
                totalOut: Int?,
                pL: Int?,
                pR: Int?
            ): Pair<Int?, Int?> {
                // v65.16 防陈旧低值锁死：若上一轮记录之和反而小于当前外牌总数，说明已进入新局或前值异常，放弃旧值约束
                val usePrev = (pL != null && pR != null && (totalOut == null || pL + pR >= totalOut))
                var l = obsL
                var r = obsR
                if (usePrev) {
                    if (l != null && l > pL!!) l = pL
                    if (r != null && r > pR!!) r = pR
                }
                if (totalOut != null && l != null && r != null && l + r != totalOut) {
                    if (usePrev && l == pL && totalOut - l in 1..pR!!) r = totalOut - l
                    else if (usePrev && r == pR && totalOut - r in 1..pL!!) l = totalOut - r
                }
                return l to r
            }

            fun play(bmp: Bitmap, now: Long, forced: Boolean, follow: Boolean, captureMs: Long) {
                val id=if (forced) "pass_only" else "play"
                if (phase!=id) {
                    enter(id)
                    retryAt=now+230
                    return
                }
                if (done || now<max(retryAt,bombUntil)) return
                val cards=vision.recognizeHandCards(bmp)
                val hand=cards.map { it.rank }
                val top=vision.recognizeTopCounter(bmp)
                val l=vision.recognizePlayed(bmp,Layout.LEFT_PLAY)
                val r=vision.recognizePlayed(bmp,Layout.RIGHT_PLAY)
                val raw=l.ifEmpty { r }
                val rival=if (GameChecks.playable(raw)) CardRules.classifyMove(raw) else null
                val invalid=(l.isNotEmpty() && !GameChecks.playable(l)) || (r.isNotEmpty() && !GameChecks.playable(r))
                if ((settled || (playing && tracker.lastHandSize() in 1..15 && hand.size > tracker.lastHandSize())) &&
                    hand.size in listOf(17,20) && GameChecks.error(hand,top)==null) reset("新牌局")
                if (journal.finalMove!=null) return
                val expected=if(autoClick) tracker.expected else null
                val err=GameChecks.error(hand,top,if (tracker.pending?.let { GameChecks.same(hand,it) }==true) null else expected)
                val reason=when {
                    !forced && err!=null -> err
                    !forced && !follow && raw.isNotEmpty() -> "自由领出时仍有对手牌"
                    invalid || ((forced || follow) && rival==null) -> "对手牌型未读全"
                    else -> null
                }
                if (reason!=null) {
                    val maxRetry=if (forced) 10 else 22
                    if (++attempts<=maxRetry) {
                        retryAt=now+420
                        updateUI(reason,"复检 $attempts/$maxRetry","")
                        return
                    }
                    if (!forced) {
                        reject(reason,bmp)
                        done=true
                        return
                    }
                }
                val who=role ?: if(hand.size==20) "landlord" else vision.detectRole(bmp)
                role=who
                progress(now)
                playing=true
                val safeHand=if (err==null) hand else emptyList()
                if (safeHand.isNotEmpty() && tracker.pending!=null) {
                    tracker.expected=safeHand
                    tracker.pending=null
                }
                tracker.observe(safeHand,l,r)
                if (tracker.bottomCardsLocked.isEmpty()) tracker.resolveBottom(who,safeHand,vision.recognizeBottomCards(bmp))
                val counts=vision.recognizeOpponentCounts(bmp,top?.values?.sum())
                val (cl,cr)=clampMonotonicOppCounts(counts.first,counts.second,top?.values?.sum(),prevCounts?.first,prevCounts?.second)
                val ln=cl ?: max(1,(if(who=="landlord_down") 20 else 17)-tracker.leftPlayedAll.size)
                val rn=cr ?: max(1,(if(who=="landlord_up") 20 else 17)-tracker.rightPlayedAll.size)
                prevCounts=ln to rn
                val outside=top ?: tracker.fallbackOutside(safeHand)
                if (top!=null) tracker.reconcileCounterDelta(top,ln,rn)
                val (right,left)=tracker.roundActions(r,l)
                val start=clock()
                val timing=mutableMapOf<String,Double>()
                val recs=if (forced) emptyList() else engine.evaluate(hand,rival,who,outside,
                    tracker.buildAligned15(right,left),left,right,tracker.leftPlayedAll,tracker.rightPlayedAll,
                    ln,rn,tracker.bombNum,tracker.remainingLandlordBottom(who,outside),tracker.myPlayedAll,
                    tracker.bottomCardsLocked,tracker.resnetActions(right,left,who),endgameSearch,tracker.getPassConstraints(who),timing=timing)
                val modelMs=clock()-start
                val mv=if (forced) Move("pass",emptyList(),0,0) else recs.firstOrNull()?.move ?: return
                val summary=recs.take(3).joinToString(" | ") { "${it.move.display()} ${(it.winProb*100).toInt()}%" }
                val label=rival?.display() ?: if(forced) "未读全" else "自由领出"
                val src=rivalSourceLabel(who,left.isNotEmpty(),right.isNotEmpty(),rival)
                updateUI("[${roleCn(who)}] $label$src",if (forced) "要不起" else summary,
                    "手${hand.size} 左$ln 右$rn · ${recs.firstOrNull()?.note.orEmpty()}")
                done=true
                if (!autoClick || (forced && !autoPassOnly)) return
                val data=mapOf("time_ms" to System.currentTimeMillis(),"hand" to hand,"role" to who,"rival" to label,"opp_n" to listOf(ln,rn),
                    "chosen" to mv.display(),"wp" to recs.firstOrNull()?.winProb,"outside_n" to outside.values.sum(),
                    "top3" to recs.take(3).map { mapOf("mv" to it.move.display(),"wp" to it.winProb,"rsn" to it.note) },
                    "timing_ms" to (timing + mapOf("vision" to start-now,"model" to modelMs,"capture" to captureMs)))
                val status=verifyPlay(myToken,bmp,mv,if (forced && err!=null) emptyList() else cards,!follow,forced)
                when(status) {
                    Verification.PENDING_FINAL -> journal.finalMove=data
                    Verification.RETRY, Verification.FAILED -> {
                        if (safeHand.isNotEmpty()) {
                            tracker.expected=safeHand
                            tracker.pending=CardRules.removeCards(safeHand,mv.cards)
                        }
                        reject("点击或余牌未确认",bmp)
                    }
                    Verification.CONFIRMED -> {
                        tracker.commitRound(right,left,who)
                        tracker.recordMyPlay(mv.cards,safeHand)
                        if (mv.type in listOf("bomb","rocket")) journal.myBombs++
                        if (recs.firstOrNull()?.note?.startsWith("残局")==true) journal.endgame=true
                        journal.turns.add(data)
                        if (rival?.type in listOf("bomb","rocket") || mv.type in listOf("bomb","rocket"))
                            bombUntil=clock()+2000
                    }
                }
                journal.log("actions",data+("verification" to status.name))
            }
            var settleLabel: String? = null
            var settleSince=0L
            fun idle(bmp: Bitmap,now: Long) {
                enter("idle")
                val settlement=vision.detectSettlementAction(bmp)
                if (settlement!=null) {
                    gate.observe(null,now)
                    val (label,roi)=settlement
                    if (settleLabel!=label) {
                        settleLabel=label
                        settleSince=now
                        return
                    }
                    if (now-settleSince<600) return
                    if (!settled && (playing || role!=null)) {
                        val result=vision.detectSettlementResult(bmp,label)
                        val who=role ?: "unknown"
                        statsStore.record(who,result)
                        journal.finish(who,result,label,tracker,modelMode)
                        settled=true
                        progress(now)
                    }
                    if (stopAfterThisGame) { stop(); return }
                    if (restEveryMin>0 && now-sessionStart>=restEveryMin*60000L) {
                        restUntil=now+restDurationMin*60000L
                        return
                    }
                    if (autoClick && autoContinue && now-lastSettle>=3000) {
                        lastSettle=now
                        val ok=button("settlement",roi)
                        updateUI("局末续局",if (ok) label else "手势失败，等待复检",statsStore.summary().formatLine())
                    }
                    return
                }
                settleLabel=null
                if (tracker.bidHand.isNotEmpty() && role==null && !vision.hasLandlordDecided(bmp)) {
                    val (a,b)=vision.opponentBids(bmp)
                    tracker.updateBids(a,b)
                }
                val inTable=vision.tableVisible(bmp)
                if (playing && !settled && inTable && now-lastScan>900 && vision.hasLandlordDecided(bmp)) {
                    lastScan=now
                    val l=vision.recognizePlayed(bmp,Layout.LEFT_PLAY)
                    val r=vision.recognizePlayed(bmp,Layout.RIGHT_PLAY)
                    if (l.isNotEmpty() || r.isNotEmpty()) tracker.observe(emptyList(),l,r,false)
                }
                if (!autoClick || !autoContinue || !AutoTapAccessibilityService.isEnabled()) return
                val nav=vision.detectLobbyAction(bmp,inTable && playing && !settled)
                if (nav?.first=="qr") {
                    qrSeen=if (now-lastQr<3000) qrSeen+1 else 1
                    lastQr=now
                    if (qrSeen==2) {
                        journal.log("navigation",mapOf("event" to "qr_login"))
                        updateUI("登录提醒","检测到扫码页，请手动登录","")
                    }
                    gate.observe(null,now)
                    return
                }
                qrSeen=0
                if (nav==null || (inTable && playing && !settled && vision.hasLandlordDecided(bmp))) {
                    gate.observe(null,now)
                    return
                }
                val (id,point,desc)=nav
                val decision=gate.observe(id,now)
                if (decision==NavigationGate.Action.WAIT) return
                if (stopAfterThisGame) { stop(); return }
                if (restEveryMin>0 && now-sessionStart>=restEveryMin*60000L) {
                    restUntil=now+restDurationMin*60000L
                    return
                }
                when(decision) {
                    NavigationGate.Action.BACK -> {
                        journal.incident("match",bmp,vision)
                        val ok=AutoTapAccessibilityService.instance?.back()==true
                        journal.log("navigation",mapOf("action" to "back","ok" to ok))
                        updateUI("匹配暂停","已发送 6 次，暂停 90 秒","")
                    }
                    NavigationGate.Action.RESTART -> recover("match",bmp,now)
                    NavigationGate.Action.PAUSE -> journal.incident("swap",bmp,vision)
                    NavigationGate.Action.TAP -> {
                        val ok=navigate(id,point)
                        gate.sent(id,ok,clock())
                        if (gate.failures==3) journal.incident("gesture",bmp,vision)
                        updateUI("自动回房",desc,if(ok) "手势已完成" else "手势失败 ${gate.failures} 次")
                    }
                    else -> Unit
                }
            }

            try {
                while (active(myToken)) {
                    Thread.sleep(pollIntervalMs)
                    if (!active(myToken)) break
                    val start=clock()
                    if (restUntil>start) {
                        updateUI("定时休息中","剩余 ${(restUntil-start+59999)/60000} 分钟","")
                        continue
                    }
                    if (restUntil>0) {
                        restUntil=0
                        motion=start
                        activity=start
                        sessionStart=start
                    }
                    if (prevAuto!=autoClick) {
                        tracker.expected=null
                        tracker.pending=null
                        prevAuto=autoClick
                        if (phase=="play" || phase=="pass_only") enter("manual_change")
                    }
                    val app=AutoTapAccessibilityService.instance?.foreground.orEmpty()
                    if (app.isNotEmpty() && app!="com.tencent.tmgp.sgame" && autoClick) {
                        gate.observe(null,start)
                        motion=start
                        activity=start
                        if (app=="com.tencent.mobileqq" || app=="com.tencent.mm") {
                            updateUI("登录中","等待返回游戏","")
                        }
                        continue
                    }
                    var bmp: Bitmap?=null
                    try {
                        bmp=acquireFrame(targetW,targetH)
                        val now=clock()
                        if (bmp==null) {
                            snapshot?.let { watchdog(it,now) }
                            continue
                        }
                        vision.yolo.clearCache()
                        journal.followUp(bmp,vision)
                        if (now-checkTime>=2000) {
                            snapshot?.recycle()
                            snapshot=bmp.copy(Bitmap.Config.ARGB_8888,false)
                            if (watchdog(bmp,now)) continue
                        }
                        if (vision.healthNotice(bmp)) {
                            motion=now
                            activity=now
                            if (phase!="health") {
                                enter("health")
                                journal.log("navigation",mapOf("event" to "health_notice"))
                                updateUI("健康提醒","等待手动确认与休息","")
                            }
                            continue
                        }
                        if (vision.isBiddingTurn(bmp)) {
                            settleLabel=null
                            opening(bmp,now,true)
                        } else if ((!playing || settled) && vision.isDoubleTurn(bmp)) {
                            settleLabel=null
                            opening(bmp,now,false)
                        } else if (vision.isPassOnlyTurn(bmp)) {
                            settleLabel=null
                            play(bmp,now,true,true,now-start)
                        } else {
                            val (mine,follow)=vision.isMyTurn(bmp)
                            if (mine) {
                                settleLabel=null
                                play(bmp,now,false,follow,now-start)
                            } else idle(bmp,now)
                        }
                        errors=0
                    } catch (e: Exception) {
                        if (!active(myToken)) break
                        if (++errors==1 || errors%10==0) {
                            journal.log("errors",mapOf("exception" to e.javaClass.simpleName,
                                "location" to e.stackTrace.firstOrNull()?.toString(),"phase" to phase))
                            updateUI("识别异常",e.javaClass.simpleName,"$errors 次")
                        }
                    } finally {
                        bmp?.recycle()
                    }
                }
            } finally {
                snapshot?.recycle()
                archive("停止或录屏结束")
            }
        }
    }
    private fun roleCn(role: String) = when (role) { "landlord" -> "地主"; "landlord_up" -> "地主上家"; else -> "地主下家" }

    private fun rivalSourceLabel(role: String, hasL: Boolean, hasR: Boolean, rival: Move?): String {
        if (rival == null || rival.type == "pass") return ""
        return when {
            hasL -> when (role) { "landlord" -> " (回左·农民)"; "landlord_down" -> " (回左·地主)"; else -> " (回左·队友)" }
            hasR -> when (role) { "landlord" -> " (回右·农民)"; "landlord_up" -> " (回右·地主)"; else -> " (回右·队友)" }
            else -> ""
        }
    }

    private fun updateUI(title: String, rec: String, sub: String) {
        mainHandler.post {
            if (overlayView != null) {
                tvTitle.text = title
                tvRecommend.text = rec
                tvSub.text = sub
            } else {
                val nm = getSystemService(Context.NOTIFICATION_SERVICE) as NotificationManager
                val prefix = if (stopAfterThisGame) "[完停] " else ""
                nm.notify(101, buildNotification("$prefix$title | $rec", sub.ifBlank { "无悬浮窗零遮挡运行中" }))
            }
        }
    }

    override fun onDestroy() {
        sessionToken++
        try { getSharedPreferences(PREFS_NAME, Context.MODE_PRIVATE).unregisterOnSharedPreferenceChangeListener(prefListener) } catch (_: Exception) {}
        releaseCaptureResources()
        super.onDestroy()
    }
}
