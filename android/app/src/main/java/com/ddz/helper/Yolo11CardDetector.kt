package com.ddz.helper

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Rect
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min

data class YoloDet(
    val rank: String,
    val cxNorm: Float,
    val cyNorm: Float,
    val x1: Int,
    val y1: Int,
    val x2: Int,
    val y2: Int,
    val score: Float
)

/**
 * 手机本地 YOLO11n 牌面检测引擎（ONNX Runtime Android）：
 * - 输入：assets/yolo/ddz_yolo.onnx（静态 [1, 3, 640, 640] RGB 0..1 Letterbox）
 * - 输出：Ultralytics YOLOv11 标准 [1, 4+15, 8400]（15 类与 CardRules.RANK_ORDER 完全一致：3..2, SJ, BJ）
 * - 后处理：100% 对齐 PC v65.20（跨类 NMS inter/minArea > 0.50、手牌纵向中位带过滤、边缘乱序残影剔除）
 */
class Yolo11CardDetector(context: Context) {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private var session: OrtSession? = null
    private var inputName: String = "images"
    private val imgSize = 640

    // 单帧缓存，避免同一帧手牌 + 左右出牌重复跑 3 次 YOLO 前向
    private var cachedBmpId: Int = -1
    private var cachedConf: Float = -1f
    private var cachedDets: List<YoloDet> = emptyList()

    // 复用缓冲区减少 GC 抖动
    private val letterboxBmp: Bitmap = Bitmap.createBitmap(imgSize, imgSize, Bitmap.Config.ARGB_8888)
    private val letterboxCanvas: Canvas = Canvas(letterboxBmp)
    private val pxBuf = IntArray(imgSize * imgSize)
    private val chwBuf = FloatArray(3 * imgSize * imgSize)

    init {
        val candidates = listOf("yolo/ddz_yolo.onnx", "ddz_yolo.onnx")
        for (path in candidates) {
            try {
                val bytes = context.assets.open(path).use { it.readBytes() }
                val opts = OrtSession.SessionOptions().apply {
                    setIntraOpNumThreads(2)
                    setInterOpNumThreads(1)
                    setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                }
                val s = env.createSession(bytes, opts)
                session = s
                inputName = s.inputNames.firstOrNull() ?: "images"
                break
            } catch (_: Exception) {}
        }
    }

    fun isAvailable(): Boolean = session != null

    fun clearCache() {
        cachedBmpId = -1
        cachedConf = -1f
        cachedDets = emptyList()
    }

    fun detectAll(bmp: Bitmap, confThresh: Float = 0.28f): List<YoloDet> {
        val sess = session ?: return emptyList()
        val bmpId = System.identityHashCode(bmp)
        if (bmpId == cachedBmpId && kotlin.math.abs(confThresh - cachedConf) < 0.001f) {
            return cachedDets
        }

        val srcW = bmp.width
        val srcH = bmp.height
        if (srcW <= 0 || srcH <= 0) return emptyList()

        // Letterbox resize to 640x640 with gray (114, 114, 114) padding
        val scale = min(imgSize.toFloat() / srcW, imgSize.toFloat() / srcH)
        val newW = (srcW * scale + 0.5f).toInt().coerceIn(1, imgSize)
        val newH = (srcH * scale + 0.5f).toInt().coerceIn(1, imgSize)
        val padX = (imgSize - newW) / 2
        val padY = (imgSize - newH) / 2

        letterboxCanvas.drawColor(Color.rgb(114, 114, 114))
        letterboxCanvas.drawBitmap(
            bmp,
            Rect(0, 0, srcW, srcH),
            Rect(padX, padY, padX + newW, padY + newH),
            android.graphics.Paint(android.graphics.Paint.FILTER_BITMAP_FLAG)
        )
        letterboxBmp.getPixels(pxBuf, 0, imgSize, 0, 0, imgSize, imgSize)

        val plane = imgSize * imgSize
        val inv255 = 1f / 255f
        for (i in 0 until plane) {
            val c = pxBuf[i]
            chwBuf[i] = ((c ushr 16) and 0xFF) * inv255
            chwBuf[plane + i] = ((c ushr 8) and 0xFF) * inv255
            chwBuf[2 * plane + i] = (c and 0xFF) * inv255
        }

        val raw = ArrayList<YoloDet>(48)
        OnnxTensor.createTensor(
            env,
            FloatBuffer.wrap(chwBuf),
            longArrayOf(1L, 3L, imgSize.toLong(), imgSize.toLong())
        ).use { inputTensor ->
            sess.run(mapOf(inputName to inputTensor)).use { result ->
                @Suppress("UNCHECKED_CAST")
                val out3d = result[0].value as Array<Array<FloatArray>>
                val mat = out3d[0] // [C, N] where C = 4 + 15 = 19, N = 8400 (or transposed [N, C])
                val numClasses = CardRules.RANK_ORDER.size
                if (mat.size == 4 + numClasses) {
                    val nPred = mat[0].size
                    val rowCx = mat[0]; val rowCy = mat[1]; val rowW = mat[2]; val rowH = mat[3]
                    for (j in 0 until nPred) {
                        var bestCls = -1
                        var bestScore = confThresh
                        for (c in 0 until numClasses) {
                            val sc = mat[4 + c][j]
                            if (sc > bestScore) {
                                bestScore = sc
                                bestCls = c
                            }
                        }
                        if (bestCls >= 0) {
                            val cx = rowCx[j]; val cy = rowCy[j]
                            val bw = rowW[j]; val bh = rowH[j]
                            val x1 = (((cx - bw * 0.5f) - padX) / scale).toInt().coerceIn(0, srcW - 1)
                            val y1 = (((cy - bh * 0.5f) - padY) / scale).toInt().coerceIn(0, srcH - 1)
                            val x2 = (((cx + bw * 0.5f) - padX) / scale).toInt().coerceIn(x1 + 1, srcW)
                            val y2 = (((cy + bh * 0.5f) - padY) / scale).toInt().coerceIn(y1 + 1, srcH)
                            val cxN = ((x1 + x2) * 0.5f) / srcW.toFloat()
                            val cyN = ((y1 + y2) * 0.5f) / srcH.toFloat()
                            raw.add(YoloDet(CardRules.RANK_ORDER[bestCls], cxN, cyN, x1, y1, x2, y2, bestScore))
                        }
                    }
                } else if (mat.isNotEmpty() && mat[0].size == 4 + numClasses) {
                    // 兼容转置输出 [1, 8400, 19]
                    for (j in mat.indices) {
                        val row = mat[j]
                        var bestCls = -1
                        var bestScore = confThresh
                        for (c in 0 until numClasses) {
                            val sc = row[4 + c]
                            if (sc > bestScore) {
                                bestScore = sc
                                bestCls = c
                            }
                        }
                        if (bestCls >= 0) {
                            val cx = row[0]; val cy = row[1]; val bw = row[2]; val bh = row[3]
                            val x1 = (((cx - bw * 0.5f) - padX) / scale).toInt().coerceIn(0, srcW - 1)
                            val y1 = (((cy - bh * 0.5f) - padY) / scale).toInt().coerceIn(0, srcH - 1)
                            val x2 = (((cx + bw * 0.5f) - padX) / scale).toInt().coerceIn(x1 + 1, srcW)
                            val y2 = (((cy + bh * 0.5f) - padY) / scale).toInt().coerceIn(y1 + 1, srcH)
                            val cxN = ((x1 + x2) * 0.5f) / srcW.toFloat()
                            val cyN = ((y1 + y2) * 0.5f) / srcH.toFloat()
                            raw.add(YoloDet(CardRules.RANK_ORDER[bestCls], cxN, cyN, x1, y1, x2, y2, bestScore))
                        }
                    }
                }
            }
        }

        // 跨类别去重（与 PC v65.20 一致：同位置重叠度 inter / minArea > 0.50 仅保留最高置信度）
        raw.sortByDescending { it.score }
        val kept = ArrayList<YoloDet>(raw.size)
        for (item in raw) {
            val aArea = max(1, (item.x2 - item.x1) * (item.y2 - item.y1))
            var dup = false
            for (k in kept) {
                val iw = max(0, min(item.x2, k.x2) - max(item.x1, k.x1))
                val ih = max(0, min(item.y2, k.y2) - max(item.y1, k.y1))
                val bArea = max(1, (k.x2 - k.x1) * (k.y2 - k.y1))
                if ((iw * ih).toFloat() / min(aArea, bArea).toFloat() > 0.50f) {
                    dup = true
                    break
                }
            }
            if (!dup) kept.add(item)
        }

        cachedBmpId = bmpId
        cachedConf = confThresh
        cachedDets = kept
        return kept
    }

    /** 底部手牌 YOLO 过滤（完全对齐 PC v65.5：纵向中位带 + 边缘孤立乱序残影剔除） */
    fun detectHand(bmp: Bitmap): List<YoloDet> {
        val all = detectAll(bmp, 0.28f)
        var dets = all.filter { it.cyNorm >= 0.65f && it.cxNorm in 0.10f..0.90f }.toMutableList()
        if (dets.isEmpty()) return emptyList()

        if (dets.size >= 3) {
            val ys = dets.map { it.cyNorm }.sorted()
            val medCy = ys[ys.size / 2]
            val band = dets.filter { it.cyNorm in (medCy - 0.085f)..(medCy + 0.085f) }
            if (band.isNotEmpty()) dets = band.toMutableList()
        }
        dets.sortBy { it.cxNorm }

        while (dets.size >= 3) {
            val rLast = CardRules.RANK_TO_VAL[dets.last().rank] ?: -1
            val rPrev = CardRules.RANK_TO_VAL[dets[dets.size - 2].rank] ?: -1
            if ((dets.last().cxNorm - dets[dets.size - 2].cxNorm) > 0.14f && rLast > rPrev) {
                dets.removeAt(dets.lastIndex)
                continue
            }
            val rFirst = CardRules.RANK_TO_VAL[dets.first().rank] ?: -1
            val rNext = CardRules.RANK_TO_VAL[dets[1].rank] ?: -1
            if ((dets[1].cxNorm - dets.first().cxNorm) > 0.14f && rFirst < rNext) {
                dets.removeAt(0)
                continue
            }
            break
        }
        // 同步 PC 端竖排 JOKER 物理校验：手牌最左前 2 张若被 YOLO 误判为 J（因竖排 JOKER 顶部就是字母 J），
        // 检查牌面下半部 y=0.855..0.940 是否存在 K/E/R 墨迹，或右侧紧邻 2/A/K/Q（手牌严格从大到小，真 J 不可能在它们左边）
        val h = bmp.height
        val w = bmp.width
        for (i in 0 until min(2, dets.size)) {
            val d = dets[i]
            if (d.rank !in listOf("J", "SJ", "BJ")) continue
            val (inkRatio, redPx, blkPx) = scanJokerBand(
                bmp,
                d.x1.coerceIn(0, w - 1),
                (h * 0.855f).toInt().coerceIn(0, h - 1),
                d.x2.coerceIn(d.x1 + 1, w),
                (h * 0.940f).toInt().coerceIn(1, h)
            )
            val rightIsBigger = (i + 1 < dets.size) && ((CardRules.RANK_TO_VAL[dets[i + 1].rank] ?: 0) > (CardRules.RANK_TO_VAL["J"] ?: 11))
            if (inkRatio > 0.10f || (d.rank == "J" && rightIsBigger)) {
                val fixedRank = if (redPx > max(3, (blkPx * 0.35f).toInt())) "BJ" else "SJ"
                dets[i] = d.copy(rank = fixedRank)
            }
        }
        return dets
    }

    /** 扫描指定矩形内红/黑笔画墨迹占比与红黑像素数，用于区分 J 与 竖排 JOKER（红=BJ 大王，黑=SJ 小王） */
    private fun scanJokerBand(bmp: Bitmap, x1: Int, y1: Int, x2: Int, y2: Int): Triple<Float, Int, Int> {
        val bw = x2 - x1; val bh = y2 - y1
        if (bw <= 0 || bh <= 0) return Triple(0f, 0, 0)
        val px = IntArray(bw * bh)
        bmp.getPixels(px, 0, bw, x1, y1, bw, bh)
        var redPx = 0; var blkPx = 0; var inkPx = 0
        for (c in px) {
            val r = Color.red(c); val g = Color.green(c); val b = Color.blue(c)
            val isRed = (r > 135 && (r - g) > 55 && (r - b) > 55 && g < 115 && (g - b) < 35)
            val isBlk = (r < 120 && g < 120 && b < 120 && kotlin.math.abs(r - b) < 35)
            if (isRed) { redPx++; inkPx++ }
            else if (isBlk) { blkPx++; inkPx++ }
        }
        return Triple(inkPx.toFloat() / px.size, redPx, blkPx)
    }

    /** 同步 PC _fix_yolo_joker：对手出牌区单出/王炸时，若 J 下方 y2+0.055H..0.115H 有竖排 OKER 墨迹则纠正为 BJ/SJ */
    private fun fixPlayedJokers(bmp: Bitmap, dets: List<YoloDet>): List<String> {
        val out = dets.map { it.rank }.toMutableList()
        if (dets.size > 2) return out
        val h = bmp.height; val w = bmp.width
        for (i in dets.indices) {
            val d = dets[i]
            if (d.rank !in listOf("J", "SJ", "BJ")) continue
            val ky1 = min(h - 1, d.y2 + (h * 0.055f).toInt())
            val ky2 = min(h, d.y2 + (h * 0.115f).toInt())
            if (ky2 <= ky1) continue
            val (inkRatio, redPx, blkPx) = scanJokerBand(bmp, d.x1.coerceIn(0, w - 1), ky1, d.x2.coerceIn(d.x1 + 1, w), ky2)
            if (inkRatio > 0.12f) {
                out[i] = if (redPx > max(3, (blkPx * 0.35f).toInt())) "BJ" else "SJ"
            }
        }
        return out
    }

    /** 左/右对手出牌区 YOLO 过滤（折行按行优先排序 + 大小王物理纠偏，非合法牌型自动回退 0.14 低置信度复检） */
    fun detectPlayed(bmp: Bitmap, isLeft: Boolean): List<String> {
        val xMin = if (isLeft) 0.10f else 0.48f
        val xMax = if (isLeft) 0.475f else 0.86f
        val yMin = if (isLeft) 0.18f else 0.20f
        val yMax = 0.395f
        val rowSplitY = if (isLeft) 0.27f else 0.295f

        fun extract(conf: Float): List<String> {
            val dets = detectAll(bmp, conf)
                .filter { it.cxNorm in xMin..xMax && it.cyNorm in yMin..yMax }
                .sortedWith(compareBy<YoloDet> { if (it.cyNorm < rowSplitY) 0 else 1 }.thenBy { it.cxNorm })
            return fixPlayedJokers(bmp, dets)
        }

        val r1 = extract(0.28f)
        if (r1.isEmpty()) return emptyList()
        val first = detectAll(bmp,.28f).filter { it.cxNorm in xMin..xMax && it.cyNorm in yMin..yMax }
        if (first.size >= 7 && (first.size >= 8 || first.maxOf { it.cyNorm } - first.minOf { it.cyNorm } > .033f)) {
            val x0 = if (isLeft) .059f else .45f
            val x1 = if (isLeft) .498f else .96f
            val crop = Bitmap.createBitmap(bmp,(x0*bmp.width).toInt(),(.098f*bmp.height).toInt(),
                ((x1-x0)*bmp.width).toInt(),(.359f*bmp.height).toInt())
            val oldId=cachedBmpId
            val oldScore=cachedConf
            val oldBoxes=cachedDets
            try {
                val zoom = detectAll(crop,.38f).map {
                    it.copy(cxNorm=x0+it.cxNorm*(x1-x0),cyNorm=.098f+it.cyNorm*.359f)
                }.filter { it.cxNorm in xMin..xMax && it.cyNorm in yMin..yMax }
                val (a,b)=zoom.partition { it.cyNorm<rowSplitY }
                if (a.size == 8 && b.size in 1..8 && zoom.size>=first.size && zoom.all { it.score >= .5f }) {
                    val ranks=(a.sortedBy { it.cxNorm }+b.sortedBy { it.cxNorm }).map { it.rank }
                    if (ranks.count { it !in r1 } <= 2 && GameChecks.playable(ranks)) return ranks
                }
            } finally {
                crop.recycle()
                cachedBmpId=oldId
                cachedConf=oldScore
                cachedDets=oldBoxes
            }
        }
        if (CardRules.classifyMove(r1) != null) return r1

        clearCache()
        val r2 = extract(0.14f)
        if (r2.isNotEmpty() && CardRules.classifyMove(r2) != null) return r2
        return r1
    }

    fun close() {
        try { session?.close() } catch (_: Exception) {}
        session = null
    }
}
