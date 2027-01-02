package com.ddz.helper

import android.app.Activity
import android.content.Context
import android.content.Intent
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.text.InputType
import android.util.DisplayMetrics
import android.view.Gravity
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.EditText
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.appcompat.widget.SwitchCompat
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

class MainActivity : AppCompatActivity() {

    private lateinit var tvStatus: TextView
    private lateinit var swShowOverlay: SwitchCompat
    private lateinit var swAutoClick: SwitchCompat
    private lateinit var swAllowBid: SwitchCompat
    private lateinit var swNoDouble: SwitchCompat
    private lateinit var swAutoPass: SwitchCompat
    private lateinit var swEndgameSearch: SwitchCompat
    private lateinit var etBidCall: EditText
    private lateinit var etBidGrab: EditText
    private lateinit var etPollMs: EditText
    private lateinit var etTapDelayMs: EditText
    private lateinit var etResnetWeight: EditText
    private lateinit var swAutoContinue: SwitchCompat
    private lateinit var etFreezeSec: EditText
    private lateinit var etRestEvery: EditText
    private lateinit var etRestDur: EditText
    private val presetBtns = mutableListOf<Triple<Button, Float, Float>>()
    private val modeBtns = mutableListOf<Pair<Button, String>>()
    private var selectedModelMode: String = "wp"

    private val exportLauncher = registerForActivityResult(ActivityResultContracts.CreateDocument("application/zip")) { uri ->
        if (uri != null) kotlin.concurrent.thread {
            val success = runCatching {
                val stream = requireNotNull(contentResolver.openOutputStream(uri))
                GameJournal.export(applicationContext,stream)
            }.isSuccess
            runOnUiThread {
                Toast.makeText(this,if (success) "日志已导出" else "导出失败，请检查可用空间",Toast.LENGTH_LONG).show()
            }
        }
    }

    private val captureLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { res ->
        if (res.resultCode == Activity.RESULT_OK && res.data != null) {
            savePrefs()
            val svc = Intent(this, OverlayHelperService::class.java).apply {
                putExtra(OverlayHelperService.EXTRA_CODE, res.resultCode)
                putExtra(OverlayHelperService.EXTRA_DATA, res.data)
            }
            startForegroundService(svc)
            Toast.makeText(this, "AI 助手已启动，请切回王者荣耀（横屏）", Toast.LENGTH_LONG).show()
            moveTaskToBack(true)
        } else {
            Toast.makeText(this, "未授予截屏权限，已取消启动", Toast.LENGTH_SHORT).show()
        }
    }

    private fun dp(v: Int): Int = (v * resources.displayMetrics.density).toInt()

    private fun roundBg(fillColor: Int, radiusDp: Int = 14, strokeColor: Int = Color.TRANSPARENT, strokeDp: Int = 0): GradientDrawable =
        GradientDrawable().apply {
            shape = GradientDrawable.RECTANGLE
            cornerRadius = dp(radiusDp).toFloat()
            setColor(fillColor)
            if (strokeDp > 0) setStroke(dp(strokeDp), strokeColor)
        }

    private fun makeCard(title: String? = null): LinearLayout {
        return LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = roundBg(Color.WHITE, 14, 0xFFE5E7EB.toInt(), 1)
            setPadding(dp(16), dp(14), dp(16), dp(14))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(12) }
            if (title != null) {
                addView(TextView(this@MainActivity).apply {
                    text = title
                    setTextColor(0xFF0F172A.toInt())
                    textSize = 14.5f
                    setTypeface(null, Typeface.BOLD)
                    setPadding(0, 0, 0, dp(8))
                })
            }
        }
    }

    private fun makeActionBtn(label: String, bgColor: Int, textColor: Int, strokeColor: Int = Color.TRANSPARENT, onClick: () -> Unit): Button {
        return Button(this).apply {
            text = label
            setTextColor(textColor)
            textSize = 13.5f
            isAllCaps = false
            background = roundBg(bgColor, 12, strokeColor, if (strokeColor != Color.TRANSPARENT) 1 else 0)
            stateListAnimator = null
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                dp(44)
            ).apply { bottomMargin = dp(8) }
            setOnClickListener { onClick() }
        }
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val sp = getSharedPreferences(OverlayHelperService.PREFS_NAME, Context.MODE_PRIVATE)

        val scroll = ScrollView(this).apply {
            fitsSystemWindows = true
            setBackgroundColor(0xFFF3F6FA.toInt())
        }
        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(dp(16), dp(36), dp(16), dp(32))
        }

        // 顶部状态卡片
        val statusCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = roundBg(0xFF0F172A.toInt(), 16)
            setPadding(dp(18), dp(16), dp(18), dp(16))
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(12) }
        }
        tvStatus = TextView(this).apply {
            setTextColor(0xFFF8FAFC.toInt())
            textSize = 13f
            setLineSpacing(dp(4).toFloat(), 1f)
        }
        statusCard.addView(tvStatus)
        root.addView(statusCard)

        // 1. 功能开关卡片
        val swCard = makeCard("核心开关")
        fun addSwitch(label: String, key: String, defVal: Boolean): SwitchCompat {
            return SwitchCompat(this).apply {
                text = label
                setTextColor(0xFF1E293B.toInt())
                textSize = 13.5f
                isChecked = sp.getBoolean(key, defVal)
                setPadding(0, dp(6), 0, dp(6))
                setOnCheckedChangeListener { _, _ -> savePrefs() }
            }.also { swCard.addView(it) }
        }
        swShowOverlay = addSwitch("显示悬浮窗（关掉则零遮挡，仅通知栏显示）", "show_overlay", true)
        swAutoClick = addSwitch("启用自动点击出牌（需开启无障碍权限）", "auto_click", false)
        swAllowBid = addSwitch("自动叫地主 / 抢地主（独立叫地主AI）", "allow_bid", true)
        swNoDouble = addSwitch("不消耗加倍卡（加倍阶段一律不加倍）", "no_double", true)
        swAutoPass = addSwitch("「要不起」自动秒点节省时间", "auto_pass_only", true)
        swEndgameSearch = addSwitch("残局精确搜索 + 中后期2步前瞻（离线强化）", "endgame_search", true)
        swAutoContinue = addSwitch("局末自动续局与大厅回房（挂机推荐）", "auto_continue", true)
        root.addView(swCard)

        // 1.5 出牌模式自由切换卡片（稳赢 WP / 高倍率 ADP，支持运行中实时热切换）
        selectedModelMode = sp.getString("model_mode", "wp") ?: "wp"
        val modeCard = makeCard("出牌模式（支持对局中途实时切换）")
        val modeRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(6) }
        }
        val modeOpts = listOf("wp" to "稳赢上星 (WP)", "adp" to "高倍率冲分 (ADP)")
        for ((idx, pair) in modeOpts.withIndex()) {
            val (mKey, mLabel) = pair
            val btn = Button(this).apply {
                text = mLabel
                textSize = 12.5f
                isAllCaps = false
                stateListAnimator = null
                setPadding(dp(6), dp(6), dp(6), dp(6))
                layoutParams = LinearLayout.LayoutParams(0, dp(38), 1f).apply {
                    if (idx == 0) rightMargin = dp(8)
                }
                setOnClickListener {
                    selectedModelMode = mKey
                    savePrefs()
                    refreshModeHighlight()
                    refreshStatus()
                }
            }
            modeBtns.add(btn to mKey)
            modeRow.addView(btn)
        }
        modeCard.addView(modeRow)
        modeCard.addView(TextView(this).apply {
            text = "WP (assets/wp/) 追求最高胜率 + 残局精算；ADP (assets/adp/) 独立追求高倍率翻倍，两套模型严格分离"
            setTextColor(0xFF64748B.toInt())
            textSize = 11f
        })
        root.addView(modeCard)
        refreshModeHighlight()

        // 2. 叫/抢地主阈值微调卡片（3 种一键参考预设 + 自定义微调）
        val bidCard = makeCard("叫地主阈值微调")
        val presetRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = dp(10) }
        }
        val presets = listOf(
            Triple("激进", -0.20f, -0.04f),
            Triple("标准（推荐）", -0.16f, 0.00f),
            Triple("保守", 0.00f, 0.10f)
        )
        for ((idx, item) in presets.withIndex()) {
            val (name, cVal, gVal) = item
            val btn = Button(this).apply {
                text = name
                textSize = 12.5f
                isAllCaps = false
                stateListAnimator = null
                setPadding(dp(6), dp(6), dp(6), dp(6))
                layoutParams = LinearLayout.LayoutParams(0, dp(36), 1f).apply {
                    if (idx < presets.lastIndex) rightMargin = dp(8)
                }
                setOnClickListener {
                    etBidCall.setText(String.format("%.2f", cVal))
                    etBidGrab.setText(String.format("%.2f", gVal))
                    savePrefs()
                    refreshPresetHighlight()
                }
            }
            presetBtns.add(Triple(btn, cVal, gVal))
            presetRow.addView(btn)
        }
        bidCard.addView(presetRow)

        val curCall = sp.getFloat("bid_call_thresh", -0.16f)
        val curGrab = sp.getFloat("bid_grab_thresh", 0.00f)
        val inputRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        fun makeSignedNumInput(initVal: Float): EditText = EditText(this).apply {
            setText(String.format("%.2f", initVal))
            inputType = InputType.TYPE_CLASS_NUMBER or InputType.TYPE_NUMBER_FLAG_DECIMAL or InputType.TYPE_NUMBER_FLAG_SIGNED
            textSize = 13.5f
            gravity = Gravity.CENTER
            setTextColor(0xFF0F172A.toInt())
            background = roundBg(0xFFF8FAFC.toInt(), 8, 0xFFCBD5E1.toInt(), 1)
            setPadding(dp(8), dp(6), dp(8), dp(6))
            layoutParams = LinearLayout.LayoutParams(0, dp(38), 1f)
            setOnFocusChangeListener { _, hasFocus -> if (!hasFocus) { savePrefs(); refreshPresetHighlight() } }
        }
        inputRow.addView(TextView(this).apply {
            text = "叫地主 > "
            setTextColor(0xFF475569.toInt()); textSize = 13f
        })
        etBidCall = makeSignedNumInput(curCall)
        inputRow.addView(etBidCall)
        inputRow.addView(View(this).apply { layoutParams = LinearLayout.LayoutParams(dp(12), 1) })
        inputRow.addView(TextView(this).apply {
            text = "抢地主 > "
            setTextColor(0xFF475569.toInt()); textSize = 13f
        })
        etBidGrab = makeSignedNumInput(curGrab)
        inputRow.addView(etBidGrab)
        bidCard.addView(inputRow)

        bidCard.addView(TextView(this).apply {
            text = "参考值：激进(-0.20 / -0.04) · 标准(-0.16 / 0.00) · 保守(0.00 / 0.10)\n提示：数值越低越容易叫/抢地主；下方 ResNet 权重默认 0.90（10:90 集成）"
            setTextColor(0xFF64748B.toInt())
            textSize = 11.5f
            setPadding(0, dp(8), 0, 0)
        })
        val rnRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = dp(8) }
        }
        rnRow.addView(TextView(this).apply {
            text = "ResNet 权重 (0~1)："
            setTextColor(0xFF475569.toInt()); textSize = 13f
        })
        etResnetWeight = makeSignedNumInput(sp.getFloat("resnet_weight", 0.90f))
        rnRow.addView(etResnetWeight)
        bidCard.addView(rnRow)

        val guardRow = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = dp(8) }
        }
        fun makeIntInput(initVal: Int): EditText = EditText(this).apply {
            setText(initVal.toString())
            inputType = InputType.TYPE_CLASS_NUMBER
            textSize = 13f
            gravity = Gravity.CENTER
            setTextColor(0xFF0F172A.toInt())
            background = roundBg(0xFFF8FAFC.toInt(), 8, 0xFFCBD5E1.toInt(), 1)
            setPadding(dp(6), dp(5), dp(6), dp(5))
            layoutParams = LinearLayout.LayoutParams(0, dp(36), 1f)
            setOnFocusChangeListener { _, hasFocus -> if (!hasFocus) savePrefs() }
        }
        guardRow.addView(TextView(this).apply { text = "卡死(秒):"; setTextColor(0xFF475569.toInt()); textSize = 12f })
        etFreezeSec = makeIntInput(sp.getInt("freeze_watchdog_sec", 180))
        guardRow.addView(etFreezeSec)
        guardRow.addView(TextView(this).apply { text = " 休间隔(分):"; setTextColor(0xFF475569.toInt()); textSize = 12f })
        etRestEvery = makeIntInput(sp.getInt("rest_every_min", 0))
        guardRow.addView(etRestEvery)
        guardRow.addView(TextView(this).apply { text = " 休(分):"; setTextColor(0xFF475569.toInt()); textSize = 12f })
        etRestDur = makeIntInput(sp.getInt("rest_duration_min", 15))
        guardRow.addView(etRestDur)
        bidCard.addView(guardRow)
        root.addView(bidCard)
        refreshPresetHighlight()

        // 3. 识别与点击频率卡片
        val freqCard = makeCard("频率设置")
        fun makeFreqRow(label: String, defVal: Long): EditText {
            val row = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { bottomMargin = dp(8) }
            }
            row.addView(TextView(this).apply {
                text = label
                setTextColor(0xFF334155.toInt())
                textSize = 13f
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            })
            val et = EditText(this).apply {
                setText(defVal.toString())
                inputType = InputType.TYPE_CLASS_NUMBER
                textSize = 13.5f
                gravity = Gravity.CENTER
                setTextColor(0xFF0F172A.toInt())
                background = roundBg(0xFFF8FAFC.toInt(), 8, 0xFFCBD5E1.toInt(), 1)
                setPadding(dp(8), dp(6), dp(8), dp(6))
                layoutParams = LinearLayout.LayoutParams(dp(84), dp(36))
            }
            row.addView(et)
            freqCard.addView(row)
            return et
        }
        etPollMs = makeFreqRow("画面识别间隔（毫秒，推荐 250）", sp.getLong("poll_interval_ms", 250L))
        etTapDelayMs = makeFreqRow("多张选牌点击间隔（毫秒，推荐 160）", sp.getLong("tap_delay_ms", 160L))
        root.addView(freqCard)

        // 4. 操作按钮卡片
        val actCard = makeCard("权限与启动")
        actCard.addView(makeActionBtn("1. 授予悬浮窗权限", 0xFFEFF6FF.toInt(), 0xFF1D4ED8.toInt(), 0xFFBFDBFE.toInt()) {
            startActivity(Intent(Settings.ACTION_MANAGE_OVERLAY_PERMISSION, Uri.parse("package:$packageName")))
        })
        actCard.addView(makeActionBtn("2. 开启无障碍权限（仅自动点击需要）", 0xFFEFF6FF.toInt(), 0xFF1D4ED8.toInt(), 0xFFBFDBFE.toInt()) {
            startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
            Toast.makeText(this, "请在「已下载的应用」中开启「HokDDZHelper」", Toast.LENGTH_LONG).show()
        })
        actCard.addView(makeActionBtn("3. 保存配置并启动 AI 助手", 0xFF0D9488.toInt(), Color.WHITE) {
            savePrefs()
            if (swShowOverlay.isChecked && !Settings.canDrawOverlays(this)) {
                Toast.makeText(this, "请先点击「1. 授予悬浮窗权限」", Toast.LENGTH_SHORT).show()
                return@makeActionBtn
            }
            if (swAutoClick.isChecked && !AutoTapAccessibilityService.isEnabled()) {
                Toast.makeText(this, "你已开启自动点击，请先点击「2. 开启无障碍权限」", Toast.LENGTH_LONG).show()
                return@makeActionBtn
            }
            val mgr = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            captureLauncher.launch(mgr.createScreenCaptureIntent())
        })
        actCard.addView(makeActionBtn("4. 停止 AI 助手", 0xFFFEF2F2.toInt(), 0xFFDC2626.toInt(), 0xFFFECACA.toInt()) {
            stopService(Intent(this, OverlayHelperService::class.java))
            Toast.makeText(this, "已停止 AI 助手", Toast.LENGTH_SHORT).show()
        })
        actCard.addView(makeActionBtn("5. 导出战绩、日志与现场截图",0xFFEFF6FF.toInt(),0xFF1D4ED8.toInt()) {
            exportLauncher.launch("HokDDZ-Pro-${System.currentTimeMillis()}.zip")
        })
        root.addView(actCard)

        // 5. 快速使用教程卡片
        val guideCard = makeCard("快速使用教程")
        guideCard.addView(TextView(this).apply {
            text = """
                |1. 首次使用先点「1. 授予悬浮窗权限」；如需自动出牌，再点「2. 开启无障碍权限」在“已下载的应用”中打开「HokDDZHelper」（若变灰，先到应用信息右上角点“允许受限设置”）。
                |2. 上方可随时切换「激进 / 标准 / 保守」叫地主预设或手动输入阈值，改完点击「3. 保存配置并启动」。
                |3. 悬浮条停靠右上角且支持拖动记忆位置，右上角「自动:开/关」可对局中途一键切回手打，「隐」可一键隐藏。
                |4. 防后台清理：手机设置 → 应用管理 → HokDDZHelper → 电池设为“无限制”并允许自启动，在多任务栏加锁即可。
            """.trimMargin()
            setTextColor(0xFF475569.toInt())
            textSize = 12f
            setLineSpacing(dp(3).toFloat(), 1f)
        })
        root.addView(guideCard)

        scroll.addView(root)
        setContentView(scroll)
    }

    override fun onResume() {
        super.onResume()
        refreshStatus()
    }

    private fun refreshModeHighlight() {
        for ((btn, mKey) in modeBtns) {
            val active = (mKey == selectedModelMode)
            btn.background = roundBg(
                if (active) 0xFF0D9488.toInt() else 0xFFF1F5F9.toInt(),
                8,
                if (active) 0xFF0F766E.toInt() else 0xFFCBD5E1.toInt(),
                1
            )
            btn.setTextColor(if (active) Color.WHITE else 0xFF334155.toInt())
            btn.setTypeface(null, if (active) Typeface.BOLD else Typeface.NORMAL)
        }
    }

    private fun refreshPresetHighlight() {
        val c = etBidCall.text.toString().toFloatOrNull() ?: -0.16f
        val g = etBidGrab.text.toString().toFloatOrNull() ?: 0.00f
        for ((btn, pc, pg) in presetBtns) {
            val active = abs(c - pc) < 0.005f && abs(g - pg) < 0.005f
            if (active) {
                btn.background = roundBg(0xFF0D9488.toInt(), 10)
                btn.setTextColor(Color.WHITE)
            } else {
                btn.background = roundBg(0xFFF1F5F9.toInt(), 10, 0xFFCBD5E1.toInt(), 1)
                btn.setTextColor(0xFF334155.toInt())
            }
        }
    }

    private fun refreshStatus() {
        val yoloReady = listOf("yolo/ddz_yolo.onnx", "ddz_yolo.onnx").any {
            try { assets.open(it).close(); true } catch (_: Exception) { false }
        }
        val wpReady = listOf("wp/landlord.onnx", "wp/landlord_up.onnx", "wp/landlord_down.onnx").count {
            try { assets.open(it).close(); true } catch (_: Exception) { false }
        }
        val rnReady = listOf("resnet/landlord.onnx", "resnet/landlord_up.onnx", "resnet/landlord_down.onnx").count {
            try { assets.open(it).close(); true } catch (_: Exception) { false }
        }
        val adpReady = listOf("adp/landlord.onnx", "adp/landlord_up.onnx", "adp/landlord_down.onnx").count {
            try { assets.open(it).close(); true } catch (_: Exception) { false }
        }
        val bidReady = try { assets.open("bid_sl.onnx").close(); true } catch (_: Exception) { false }
        val modeTag = if (selectedModelMode == "adp") {
            if (adpReady == 3) "当前ADP" else "ADP缺失!"
        } else {
            when {
                wpReady == 3 && rnReady == 3 -> "当前WP+RN"
                wpReady == 3 -> "当前WP"
                rnReady == 3 -> "当前RN"
                else -> "WP缺失!"
            }
        }
        val modelDesc = "WP $wpReady/3" + (if (rnReady > 0) " | RN $rnReady/3" else "") + " | ADP $adpReady/3" + (if (bidReady) " | 叫地主AI" else "") + " ($modeTag)"
        val tplCount = try { assets.list("templates")?.size ?: 0 } catch (_: Exception) { 0 }
        val overlayOk = if (Settings.canDrawOverlays(this)) "已开启" else "未开启"
        val accOk = if (AutoTapAccessibilityService.isEnabled()) "已开启" else "未开启"
        val (pw, ph) = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val b = (getSystemService(Context.WINDOW_SERVICE) as WindowManager).maximumWindowMetrics.bounds
            b.width() to b.height()
        } else {
            val dm = DisplayMetrics()
            @Suppress("DEPRECATION")
            (getSystemService(Context.WINDOW_SERVICE) as WindowManager).defaultDisplay.getRealMetrics(dm)
            dm.widthPixels to dm.heightPixels
        }
        val longS = max(pw, ph); val shortS = min(pw, ph)
        val ar = if (shortS > 0) longS.toFloat() / shortS.toFloat() else 2.20f
        val arStr = String.format("%.2f:1", ar)
        val fitHint = if (ar in 1.55f..2.50f) "已自动适配" else "非常规比例"

        val yoloDesc = if (yoloReady) "YOLO11n 已就绪" else "未放入(回退模板)"
        val statsLine = MatchStatsStore(this).summary().formatLine()
        tvStatus.text = "HokDDZHelper Pro v2.5.0 · 对齐 PC v65.32\n" +
            "• 视觉引擎：$yoloDesc   |   模板：$tplCount 张\n" +
            "• 推理引擎：$modelDesc\n" +
            "• 悬浮窗：$overlayOk   |   无障碍点击：$accOk\n" +
            "• 屏幕适配：${longS}×${shortS} ($arStr，$fitHint)\n" +
            "• $statsLine"
    }

    private fun savePrefs() {
        val poll = etPollMs.text.toString().toLongOrNull()?.coerceIn(100L, 2000L) ?: 250L
        val tap = etTapDelayMs.text.toString().toLongOrNull()?.coerceIn(80L, 400L) ?: 160L
        val callT = etBidCall.text.toString().toFloatOrNull()?.coerceIn(-0.50f, 0.50f) ?: -0.16f
        val grabT = etBidGrab.text.toString().toFloatOrNull()?.coerceIn(-0.40f, 0.60f) ?: 0.00f
        val rnW = etResnetWeight.text.toString().toFloatOrNull()?.coerceIn(0.00f, 1.00f) ?: 0.90f
        getSharedPreferences(OverlayHelperService.PREFS_NAME, Context.MODE_PRIVATE).edit()
            .putBoolean("show_overlay", swShowOverlay.isChecked)
            .putBoolean("auto_click", swAutoClick.isChecked)
            .putBoolean("allow_bid", swAllowBid.isChecked)
            .putBoolean("no_double", swNoDouble.isChecked)
            .putBoolean("auto_pass_only", swAutoPass.isChecked)
            .putBoolean("endgame_search", swEndgameSearch.isChecked)
            .putString("model_mode", selectedModelMode)
            .putLong("poll_interval_ms", poll)
            .putLong("tap_delay_ms", tap)
            .putFloat("bid_call_thresh", callT)
            .putFloat("bid_grab_thresh", grabT)
            .putFloat("resnet_weight", rnW)
            .putBoolean("auto_continue", swAutoContinue.isChecked)
            .putInt("freeze_watchdog_sec", etFreezeSec.text.toString().toIntOrNull()?.coerceIn(0, 1800) ?: 180)
            .putInt("rest_every_min", etRestEvery.text.toString().toIntOrNull()?.coerceIn(0, 600) ?: 0)
            .putInt("rest_duration_min", etRestDur.text.toString().toIntOrNull()?.coerceIn(1, 180) ?: 15)
            .apply()
    }
}
