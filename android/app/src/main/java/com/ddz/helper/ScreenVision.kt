package com.ddz.helper

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.graphics.Color
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class Roi(val x1: Float, val y1: Float, val x2: Float, val y2: Float)
data class DetectedCard(val rank: String, val cxNorm: Float, val y1Norm: Float = 0f, val score: Float = 0f)

object Layout {
    val HAND_RANK = Roi(0.115f, 0.705f, 0.885f, 0.795f)
    val BTN_PASS_INNER = Roi(0.270f, 0.585f, 0.365f, 0.635f)
    val BTN_CENTER_INNER = Roi(0.480f, 0.585f, 0.575f, 0.635f)
    val BTN_PLAY = Roi(0.612f, 0.568f, 0.747f, 0.650f)
    val BTN_PLAY_LEAD = Roi(0.461f, 0.568f, 0.595f, 0.650f)
    val BTN_BID = Roi(0.332f, 0.568f, 0.466f, 0.650f)
    val BTN_NO_BID = Roi(0.552f, 0.568f, 0.686f, 0.650f)
    val CLOCK = Roi(0.395f, 0.540f, 0.455f, 0.655f)
    val CLOCK_CENTER = Roi(0.480f, 0.545f, 0.540f, 0.655f)
    val LEFT_PLAY = Roi(0.138f, 0.208f, 0.405f, 0.266f)
    val LEFT_PLAY_ROW2 = Roi(0.138f, 0.268f, 0.405f, 0.326f)
    val RIGHT_PLAY = Roi(0.500f, 0.238f, 0.820f, 0.296f)
    val RIGHT_PLAY_ROW2 = Roi(0.500f, 0.298f, 0.820f, 0.356f)
    val BOTTOM_CARDS = Roi(0.268f, 0.008f, 0.338f, 0.058f)
    val BADGE_LEFT = Roi(0.345f, 0.115f, 0.395f, 0.205f)
    val BADGE_RIGHT = Roi(0.690f, 0.140f, 0.790f, 0.230f)
    val BADGE_SELF = Roi(0.120f, 0.260f, 0.175f, 0.355f)
    val COUNT_LEFT = Roi(0.430f, 0.128f, 0.560f, 0.196f)
    val COUNT_RIGHT = Roi(0.780f, 0.158f, 0.930f, 0.224f)
    val BTN_PASS_TAP = Roi(0.252f, 0.568f, 0.386f, 0.650f)
    val BTN_SETTLE_FAR_RIGHT = Roi(0.822f, 0.878f, 0.938f, 0.948f)
    val BTN_SETTLE_MID_RIGHT = Roi(0.672f, 0.886f, 0.780f, 0.942f)
    val BTN_STREAK_AGAIN = Roi(0.508f, 0.896f, 0.616f, 0.956f)

    // 基准长宽比 2.20 (3168x1440)；王者荣耀斗地主采用按高度等比缩放的居中 UI，
    // 任意不同长宽比手机/平板 (16:9 ~ 21:9 / 折叠屏) 均可按 (REF_AR / curAR) 自动换算横向坐标
    const val REF_AR = 2.20f

    fun xScale(w: Int, h: Int): Float {
        if (w <= 0 || h <= 0) return 1f
        val ar = w.toFloat() / h.toFloat()
        return (REF_AR / ar).coerceIn(0.80f, 1.50f)
    }

    fun adaptX(xRef: Float, w: Int, h: Int): Float =
        (0.5f + (xRef - 0.5f) * xScale(w, h)).coerceIn(0.01f, 0.99f)

    fun adaptRoi(roi: Roi, w: Int, h: Int): Roi {
        val sc = xScale(w, h)
        if (kotlin.math.abs(sc - 1f) < 0.005f) return roi
        val nx1 = (0.5f + (roi.x1 - 0.5f) * sc).coerceIn(0.01f, 0.98f)
        val nx2 = (0.5f + (roi.x2 - 0.5f) * sc).coerceIn(nx1 + 0.01f, 0.99f)
        return Roi(nx1, roi.y1, nx2, roi.y2)
    }
}

class ScreenVision(context: Context) {
    private val templates = mutableMapOf<String, MutableList<FloatArray>>()
    private val signals = FrameSignals(context.assets.open("bottom_ranks.bin"))

    fun normalized(bmp: Bitmap, height: Int = 460): IntArray {
        val scaled = Bitmap.createScaledBitmap(bmp,1024,460,true)
        val px = IntArray(1024*height)
        scaled.getPixels(px,0,1024,0,0,1024,height)
        if (scaled !== bmp) scaled.recycle()
        return px
    }

    fun tableVisible(bmp: Bitmap): Boolean {
        fun white(r: Roi, t: Int) = hsvRatio(bmp,r) { _,s,v -> (1-s)*v*255 > t }
        return white(Roi(.35f,.052f,.725f,.082f),150) >= .55 ||
            (white(Roi(.47f,.016f,.53f,.083f),175) > .48 &&
             white(Roi(.463f,.016f,.467f,.083f),140) < .35 &&
             white(Roi(.533f,.016f,.537f,.083f),140) < .35)
    }

    fun healthNotice(bmp: Bitmap): Boolean =
        hsvBoxRatio(bmp,.455f,.615f,.540f,.675f,190f,236f,.35f,.47f)>=.55f &&
        hsvBoxRatio(bmp,.555f,.615f,.640f,.675f,190f,236f,.35f,.47f)>=.55f &&
        hsvBoxRatio(bmp,.658f,.615f,.742f,.675f,32f,68f,.31f,.51f)>=.45f

    fun opponentBids(bmp: Bitmap): Pair<Int,Int> {
        fun side(x: Float, badge: Roi): Int {
            val r = Layout.adaptRoi(Roi(x,.295f,x+.13f,.405f),bmp.width,bmp.height)
            val w = bmp.width
            val h = bmp.height
            val x0 = (w*r.x1).toInt()
            val y0 = (h*r.y1).toInt()
            val bw = (w*(r.x2-r.x1)).toInt()
            val bh = (h*(r.y2-r.y1)).toInt()
            val p = IntArray(bw*bh)
            bmp.getPixels(p,0,bw,x0,y0,bw,bh)
            val hsv = FloatArray(3)
            var first = bw
            var top = bh
            var bottom = 0
            var n = 0
            for (i in p.indices) {
                Color.colorToHSV(p[i],hsv)
                if (hsv[0] in 36f..68f && hsv[1]>=.47f && hsv[2]>=.705f) {
                    first=min(first,i%bw)
                    top=min(top,i/bw)
                    bottom=max(bottom,i/bw)
                    n++
                }
            }
            if (n.toFloat()/p.size !in .08f.. .45f) return 0
            val end = min(bw,first+(.036*w).toInt())
            var white = 0
            for (j in top..bottom) for (i in first until end) {
                Color.colorToHSV(p[j*bw+i],hsv)
                if (hsv[1]<.157f && hsv[2]>.88f) white++
            }
            if (white < (end-first)*(bottom-top+1)*.18) return -1
            return if (hsvRatio(bmp,badge) { a,s,v -> a in 36f..68f && s>.47f && v>.705f } >=.06) 2 else 1
        }
        return side(.285f,Roi(.31f,.215f,.40f,.295f)) to side(.645f,Roi(.665f,.215f,.76f,.295f))
    }

    private val tplW = 28
    private val tplH = 36

    private val counterRanks = listOf("BJ", "SJ", "2", "A", "K", "Q", "J", "10", "9", "8", "7", "6", "5", "4", "3")
    private val counterCenters = floatArrayOf(
        0.3594f, 0.3984f, 0.4307f, 0.4546f, 0.4785f,
        0.5029f, 0.5264f, 0.5508f, 0.5742f, 0.5986f,
        0.6221f, 0.6465f, 0.6709f, 0.6943f, 0.7188f
    )
    private val counterTpls: Map<Int, FloatArray> = mapOf(
        0 to asciiToVec(listOf("...####...",".########.","##########","##########","####..####","####..####","####..####","####..####","####..####","####..####","####.#####","##########","##########",".########.")),
        1 to asciiToVec(listOf("....######",".#########","##########","##########","##########","....######","....######","....######","....######","....######","....######","....######","....######","....######")),
        2 to asciiToVec(listOf("...###....",".########.","##########","##########","###..#####",".....#####",".....#####","....#####.","...#####..","...####...","..#####...",".#########","##########","##########")),
        3 to asciiToVec(listOf("...####...","#########.","#########.","########..","...####...","..#####...","..#######.","..########","...#######","......####",".....#####","##########","#########.","#########.")),
        4 to asciiToVec(listOf(".....###..","....#####.","...######.","...######.","..#######.","..#######.",".########.",".###.####.","##########","##########","##########",".#########",".....####.",".....####."))
    )
    private val badgeTpls: Map<Int, FloatArray> = mapOf(
        0 to asciiToVec(listOf(".######...","########..","#########.","###...###.","###...####","###...####","###...####","###...####","###...####","###...####","###...###.","#########.","########..",".######...")),
        1 to asciiToVec(listOf(".....#####","##########","##########","##########","..########","...#######","...#######","...#######","...#######","...#######","....######",".....#####",".....#####",".....#####")),
        2 to asciiToVec(listOf("..######..",".########.","##########","###...####","......####","......####",".....####.",".....###..","...#####..","...#####..","..####....","..#######.",".#########","##########")),
        3 to asciiToVec(listOf("##########","#########.","########..","...#####..","..#####...","..#####...","..######..",".....#####","......####",".......###",".......###","##########","##########","..######..")),
        4 to asciiToVec(listOf(".....#####","....######","...#######","..########","..########","..########","..#..#####","###..#####","##########","##########","##########",".....#####",".....#####",".....#####")),
        5 to asciiToVec(listOf("#########.","########..","########..","###.......","#####.....","########..","##########","##########","......####","......####","......####","##########","#########.",".#######..")),
        6 to asciiToVec(listOf("....###...","...####...","...###....","..####....",".#####....",".######...",".########.","##########","#####..###","####...###","####...###","##########",".#########",".########.")),
        7 to asciiToVec(listOf("##########","##########","##########",".....#####",".....####.",".....###..",".....###..","....####..","...#####..","...####...","..#####...","..###.....","..###.....","..###.....")),
        8 to asciiToVec(listOf("..######..",".########.","##########","####..####","##########","##########","##########","##########","#####.####","####...###","###....###","##########","##########",".########.")),
        9 to asciiToVec(listOf(".######...","########..","#########.","###...####","###...####","###..#####","##########",".########.","....#####.","....#####.","....###...","....###...","....###...","...###...."))
    )

    val yolo = Yolo11CardDetector(context)

    init { loadTemplates(context) }

    fun hasYolo(): Boolean = yolo.isAvailable()
    fun templateCount(): Int = templates.size
    fun close() { yolo.close() }

    private fun asciiToVec(rows: List<String>): FloatArray {
        val rh = rows.size
        val rw = if (rh > 0) rows[0].length else 0
        val out = FloatArray(rh * rw)
        for (y in 0 until rh) for (x in 0 until rw) out[y * rw + x] = if (rows[y][x] == '#') 1f else 0f
        return out
    }

    private fun loadTemplates(context: Context) {
        val list = try { context.assets.list("templates") ?: emptyArray() } catch (_: Exception) { emptyArray() }
        for (fname in list) {
            if (!fname.endsWith(".png", ignoreCase = true)) continue
            val rank = fname.substringBeforeLast(".").substringBefore("_").uppercase()
            if (rank !in CardRules.RANK_TO_VAL) continue
            try {
                val bmp = context.assets.open("templates/$fname").use { BitmapFactory.decodeStream(it) } ?: continue
                val scaled = Bitmap.createScaledBitmap(bmp, tplW, tplH, true)
                val px = IntArray(tplW * tplH)
                scaled.getPixels(px, 0, tplW, 0, 0, tplW, tplH)
                val vec = FloatArray(px.size) { i -> Color.red(px[i]) / 255f }
                templates.getOrPut(rank) { mutableListOf() }.add(vec)
            } catch (_: Exception) {}
        }
    }

    private fun hsvRatio(bmp: Bitmap, roi: Roi, pred: (Float, Float, Float) -> Boolean): Float {
        val w = bmp.width; val h = bmp.height
        val r = Layout.adaptRoi(roi, w, h)
        val x1 = (r.x1 * w).toInt().coerceIn(0, w - 1)
        val y1 = (r.y1 * h).toInt().coerceIn(0, h - 1)
        val bw = ((r.x2 - r.x1) * w).toInt().coerceAtLeast(1).coerceAtMost(w - x1)
        val bh = ((r.y2 - r.y1) * h).toInt().coerceAtLeast(1).coerceAtMost(h - y1)
        val px = IntArray(bw * bh)
        bmp.getPixels(px, 0, bw, x1, y1, bw, bh)
        var hits = 0
        val hsv = FloatArray(3)
        for (c in px) {
            Color.colorToHSV(c, hsv)
            if (pred(hsv[0], hsv[1], hsv[2])) hits++
        }
        return hits.toFloat() / px.size
    }

    private fun yellowRatio(bmp: Bitmap, roi: Roi) = hsvRatio(bmp, roi) { h, s, v -> h in 30f..72f && s > 0.37f && v > 0.66f }
    private fun whiteRatio(bmp: Bitmap, roi: Roi) = hsvRatio(bmp, roi) { _, s, v -> s < 0.22f && v > 0.86f }
    private fun brightRatio(bmp: Bitmap, roi: Roi) = hsvRatio(bmp, roi) { _, s, v -> s < 0.35f && v > 0.82f }
    private fun orangeRatio(bmp: Bitmap, roi: Roi) = hsvRatio(bmp, roi) { h, s, v -> h in 16f..56f && s > 0.47f && v > 0.62f }
    private fun grayBtnRatio(bmp: Bitmap, roi: Roi) = hsvRatio(bmp, roi) { _, s, v -> s < 0.22f && v in 0.55f..0.96f }

    fun hasLandlordDecided(bmp: Bitmap): Boolean =
        orangeRatio(bmp, Layout.BADGE_LEFT) > 0.04f ||
        orangeRatio(bmp, Layout.BADGE_RIGHT) > 0.04f ||
        orangeRatio(bmp, Layout.BADGE_SELF) > 0.06f

    private val bidGrabTpl: FloatArray = asciiToVec(listOf(
        ".###...#####..", ".###..#######.", "#########.###.", "#########..##.",
        ".############.", ".###..#######.", ".####.#######.", ".#######...##.",
        "#####.##...##.", "####..##...##.", ".###..##...##.", ".###..##......",
        ".###..########", ".###..########"
    ))
    private val bidCallTpl: FloatArray = asciiToVec(listOf(
        "######.##..###", "#########..###", "#########..###", "##..#####..###",
        "##..#####..###", "##..#####..###", "##..#####..###", "##..######.###",
        "##..##########", "##..##########", "###.##########", "######.....###",
        "######.....###", "...........###"
    ))

    /** 区分当前按钮是「叫地主」("call") 还是「抢地主」("grab")，交叉相关 -0.17 几乎不可能误判 */
    fun detectBidType(bmp: Bitmap): String {
        val w = bmp.width; val h = bmp.height
        val xSc = Layout.xScale(w, h)
        val r = Layout.adaptRoi(Roi(0.365f, 0.582f, 0.435f, 0.638f), w, h)
        val x1 = (r.x1 * w).toInt().coerceIn(0, w - 1)
        val y1 = (r.y1 * h).toInt().coerceIn(0, h - 1)
        val cw = ((r.x2 - r.x1) * w).toInt().coerceAtLeast(1).coerceAtMost(w - x1)
        val ch = ((r.y2 - r.y1) * h).toInt().coerceAtLeast(1).coerceAtMost(h - y1)
        if (cw < 10 || ch < 8) return "call"
        val px = IntArray(cw * ch)
        bmp.getPixels(px, 0, cw, x1, y1, cw, ch)
        val ink = BooleanArray(cw * ch) { i ->
            val c = px[i]
            (Color.red(c) + Color.green(c) + Color.blue(c)) / 3 < 135
        }
        val cs = IntArray(cw)
        for (x in 0 until cw) for (y in 0 until ch) if (ink[y * cw + x]) cs[x]++
        val raw = mutableListOf<Pair<Int, Int>>()
        var inS = false; var st = 0
        for (x in 0 until cw) {
            if (cs[x] >= 1 && !inS) { inS = true; st = x }
            else if (cs[x] == 0 && inS) { inS = false; if (x - st >= 2) raw.add(st to x) }
        }
        if (inS && cw - st >= 2) raw.add(st to cw)
        if (raw.isEmpty()) return "call"

        val mergeGap = max(3, (3 * w / 1024f * xSc).toInt())
        val maxCharW = max(14, (0.022f * w * xSc).toInt())
        val merged = mutableListOf<Pair<Int, Int>>()
        for ((s, e) in raw) {
            if (merged.isNotEmpty() && s - merged.last().second <= mergeGap && e - merged.last().first <= maxCharW) {
                merged[merged.lastIndex] = merged.last().first to e
            } else merged.add(s to e)
        }
        val (s0, e0) = merged[0]
        var yt = ch; var yb = -1
        for (y in 0 until ch) for (x in s0 until e0) if (ink[y * cw + x]) {
            if (y < yt) yt = y; if (y > yb) yb = y
        }
        if (yb < yt) return "call"
        val dw = e0 - s0; val dh = yb - yt + 1
        val g = FloatArray(196)
        for (ty in 0 until 14) {
            val iy0 = (yt + ty * dh / 14).coerceIn(yt, yb)
            val iy1 = (yt + (ty + 1) * dh / 14 + 1).coerceIn(iy0 + 1, yb + 1)
            for (tx in 0 until 14) {
                val ix0 = (s0 + tx * dw / 14).coerceIn(s0, e0 - 1)
                val ix1 = (s0 + (tx + 1) * dw / 14 + 1).coerceIn(ix0 + 1, e0)
                var sum = 0f; var cnt = 0
                for (yy in iy0 until iy1) for (xx in ix0 until ix1) {
                    if (ink[yy * cw + xx]) sum += 1f
                    cnt++
                }
                g[ty * 14 + tx] = if (cnt > 0) sum / cnt else 0f
            }
        }
        val scGrab = ncc(g, bidGrabTpl)
        val scCall = ncc(g, bidCallTpl)
        return if (scGrab > scCall) "grab" else "call"
    }

    fun isBiddingTurn(bmp: Bitmap): Boolean =
        !hasLandlordDecided(bmp) && yellowRatio(bmp, Layout.BTN_BID) > 0.45f && brightRatio(bmp, Layout.BTN_NO_BID) > 0.40f &&
            handBand(bmp)

    private fun handBand(bmp: Bitmap): Boolean {
        val w=bmp.width
        val h=bmp.height
        val x=Layout.adaptX(.21f,w,h)
        val width=((1-2*x)*w).toInt().coerceAtLeast(1)
        val height=(h*.08f).toInt().coerceAtLeast(1)
        val pixels=IntArray(width*height)
        bmp.getPixels(pixels,0,width,(w*x).toInt(),(h*.85f).toInt(),width,height)
        return FrameSignals.handBand(pixels)
    }

    fun isDoubleCardEmpty(bmp: Bitmap): Boolean =
        grayBtnRatio(bmp, Layout.BTN_BID) > 0.50f && orangeRatio(bmp, Layout.CLOCK_CENTER) > 0.12f

    fun isDoubleTurn(bmp: Bitmap): Boolean {
        if (!hasLandlordDecided(bmp) || brightRatio(bmp, Layout.BTN_NO_BID) <= 0.40f) return false
        return yellowRatio(bmp, Layout.BTN_BID) > 0.45f || isDoubleCardEmpty(bmp)
    }

    fun isPassOnlyTurn(bmp: Bitmap): Boolean {
        if (orangeRatio(bmp, Layout.CLOCK) < 0.12f) return false
        if (yellowRatio(bmp, Layout.BTN_BID) > 0.25f || yellowRatio(bmp, Layout.BTN_PLAY_LEAD) > 0.25f || yellowRatio(bmp, Layout.BTN_PLAY) > 0.25f) return false
        // 若左侧存在白色「不出」按钮，说明是正常三按钮跟牌界面，绝不是「要不起」单按钮！
        if (whiteRatio(bmp, Layout.BTN_PASS_INNER) > 0.20f) return false
        return whiteRatio(bmp, Layout.BTN_CENTER_INNER) > 0.45f
    }

    fun isMyTurn(bmp: Bitmap): Pair<Boolean, Boolean> {
        if (yellowRatio(bmp, Layout.BTN_BID) > 0.30f) return false to false
        if (orangeRatio(bmp, Layout.CLOCK) < 0.12f) return false to false
        val rightY = yellowRatio(bmp, Layout.BTN_PLAY)
        val centerY = yellowRatio(bmp, Layout.BTN_PLAY_LEAD)
        val whitePass = whiteRatio(bmp, Layout.BTN_PASS_INNER)
        if (whitePass > 0.30f || rightY > 0.45f) {
            return if (rightY > 0.45f || (whitePass > 0.45f && centerY > 0.45f)) true to true else false to false
        }
        if (rightY > 0.10f || whitePass > 0.15f) return false to false
        if (centerY > .55f) {
            val face = hsvRatio(bmp,Layout.CLOCK) { _,s,v -> (1-s)*v*255>190 }
            val left = yellowRatio(bmp,Roi(.461f,.568f,.4945f,.65f))
            val right = yellowRatio(bmp,Roi(.5615f,.568f,.595f,.65f))
            val text = hsvRatio(bmp,Roi(.4985f,.58f,.5575f,.638f)) { _,_,v -> v*255<140 }
            return FrameSignals.lead(face,left,right,text) to false
        }
        return false to false
    }

    fun detectRole(bmp: Bitmap): String {
        val l = orangeRatio(bmp, Layout.BADGE_LEFT)
        val r = orangeRatio(bmp, Layout.BADGE_RIGHT)
        val s = orangeRatio(bmp, Layout.BADGE_SELF)
        // 同步 PC v65.22：辅助检查最右侧手牌右上角斜角标（橙=地主，蓝=农民），防止头像被特效/称号挡住时误判
        val hCards = if (yolo.isAvailable()) yolo.detectHand(bmp) else emptyList()
        if (hCards.isNotEmpty()) {
            val w = bmp.width; val h = bmp.height
            val lastX2 = hCards.last().x2
            val rx1 = min(w - 2, lastX2 + (w * 0.015f).toInt()).coerceAtLeast(0)
            val rx2 = min(w, lastX2 + (w * 0.075f).toInt())
            val ry1 = (h * 0.695f).toInt().coerceIn(0, h - 1)
            val ry2 = (h * 0.785f).toInt().coerceIn(ry1 + 1, h)
            if (rx2 > rx1 + 4) {
                val px = IntArray((rx2 - rx1) * (ry2 - ry1))
                bmp.getPixels(px, 0, rx2 - rx1, rx1, ry1, rx2 - rx1, ry2 - ry1)
                val hsv = FloatArray(3)
                var orn = 0; var blu = 0
                for (c in px) {
                    Color.RGBToHSV(Color.red(c), Color.green(c), Color.blue(c), hsv)
                    if (hsv[0] in 16f..56f && hsv[1] >= 0.47f && hsv[2] >= 0.62f) orn++
                    else if (hsv[0] in 190f..250f && hsv[1] >= 0.43f && hsv[2] >= 0.55f) blu++
                }
                val ornR = orn.toFloat() / px.size
                val bluR = blu.toFloat() / px.size
                if (ornR > 0.12f && ornR > bluR * 1.5f) return "landlord"
            }
        }
        if (s > 0.08f && s >= max(l, r)) return "landlord"
        if (l >= r && l > 0.04f) return "landlord_down"
        if (r > 0.04f) return "landlord_up"
        return "landlord_down"
    }

    private fun isRankInk(c: Int): Boolean {
        val r = Color.red(c); val g = Color.green(c); val b = Color.blue(c)
        val isBlk = r < 115 && g < 115 && b < 115 && abs(r - b) < 35
        val isRed = r > 135 && (r - g) > 65 && (r - b) > 65 && g < 105 && (g - b) < 30
        return isBlk || isRed
    }

    private fun isRedInk(c: Int): Boolean {
        val r = Color.red(c); val g = Color.green(c); val b = Color.blue(c)
        return r > 135 && (r - g) > 55 && (r - b) > 55 && g < 110 && (g - b) < 30
    }

    private fun ncc(a: FloatArray, b: FloatArray): Float {
        val n = min(a.size, b.size)
        if (n == 0) return 0f
        var meanA = 0f; var meanB = 0f
        for (i in 0 until n) { meanA += a[i]; meanB += b[i] }
        meanA /= n; meanB /= n
        var num = 0f; var da = 0f; var db = 0f
        for (i in 0 until n) {
            val va = a[i] - meanA; val vb = b[i] - meanB
            num += va * vb; da += va * va; db += vb * vb
        }
        val denom = sqrt(da * db)
        return if (denom < 1e-5f) 0f else num / denom
    }

    private fun extractResampledPatch(px: IntArray, bw: Int, s: Int, e: Int, yTop: Int, yBot: Int): FloatArray {
        val pw = e - s
        val ph = yBot - yTop
        val patch = FloatArray(tplW * tplH)
        // Area/bilinear averaging over ink mask, matching cv2.resize(..., INTER_AREA)
        for (ty in 0 until tplH) {
            val fy0 = yTop + ty * ph.toFloat() / tplH
            val fy1 = yTop + (ty + 1) * ph.toFloat() / tplH
            val iy0 = fy0.toInt().coerceIn(yTop, yBot - 1)
            val iy1 = (fy1.toInt() + 1).coerceIn(iy0 + 1, yBot)
            for (tx in 0 until tplW) {
                val fx0 = s + tx * pw.toFloat() / tplW
                val fx1 = s + (tx + 1) * pw.toFloat() / tplW
                val ix0 = fx0.toInt().coerceIn(s, e - 1)
                val ix1 = (fx1.toInt() + 1).coerceIn(ix0 + 1, e)
                var sum = 0f; var cnt = 0
                for (yy in iy0 until iy1) {
                    val rowOff = yy * bw
                    for (xx in ix0 until ix1) {
                        if (isRankInk(px[rowOff + xx])) sum += 1f
                        cnt++
                    }
                }
                patch[ty * tplW + tx] = if (cnt > 0) sum / cnt else 0f
            }
        }
        return patch
    }

    private fun matchPatch(patch: FloatArray, minScore: Float, px: IntArray? = null, bw: Int = 0, s: Int = 0, e: Int = 0, yTop: Int = 0, yBot: Int = 0): Pair<String, Float> {
        var bestR = "?"; var bestS = -1f
        for ((rank, list) in templates) {
            for (tpl in list) {
                val sVal = ncc(patch, tpl)
                if (sVal > bestS) { bestS = sVal; bestR = rank }
            }
        }
        if (bestS >= minScore) {
            if (bestR in listOf("SJ", "BJ") && px != null && bw > 0) {
                var redN = 0; var blkN = 0
                for (yy in yTop until yBot) {
                    val rowOff = yy * bw
                    for (xx in s until e) {
                        val c = px[rowOff + xx]
                        if (isRedInk(c)) redN++
                        else if (isRankInk(c)) blkN++
                    }
                }
                bestR = if (redN > max(4, (blkN * 0.35f).toInt())) "BJ" else "SJ"
            }
            return bestR to bestS
        }
        return "?" to bestS.coerceAtLeast(0f)
    }

    private fun segmentAndRecognize(bmp: Bitmap, roi: Roi, mergeGapRatio: Float, minWFactor: Float, minScore: Float, mode: Int): List<String> {
        // mode: 0 = hand, 1 = opponent played, 2 = bottom 3 cards
        val w = bmp.width; val h = bmp.height
        val r = Layout.adaptRoi(roi, w, h)
        val xSc = Layout.xScale(w, h)
        val ox = (r.x1 * w).toInt().coerceIn(0, w - 1)
        val oy = (r.y1 * h).toInt().coerceIn(0, h - 1)
        val bw = ((r.x2 - r.x1) * w).toInt().coerceAtLeast(1).coerceAtMost(w - ox)
        val bh = ((r.y2 - r.y1) * h).toInt().coerceAtLeast(1).coerceAtMost(h - oy)
        val px = IntArray(bw * bh)
        bmp.getPixels(px, 0, bw, ox, oy, bw, bh)

        val colCnt = IntArray(bw)
        for (x in 0 until bw) {
            var whitePx = 0
            for (y in 0 until bh) {
                val c = px[y * bw + x]
                if ((Color.red(c) + Color.green(c) + Color.blue(c)) / 3 > 195) whitePx++
            }
            if (whitePx.toFloat() / bh > 0.12f) {
                var ink = 0
                for (y in 0 until bh) if (isRankInk(px[y * bw + x])) ink++
                colCnt[x] = ink
            }
        }

        val raw = mutableListOf<Pair<Int, Int>>()
        var inSpan = false; var st = 0
        for (x in 0 until bw) {
            if (colCnt[x] >= 2 && !inSpan) { inSpan = true; st = x }
            else if (colCnt[x] < 2 && inSpan) { inSpan = false; if (x - st >= 3) raw.add(st to x) }
        }
        if (inSpan && bw - st >= 3) raw.add(st to bw)

        val mergePx = max(3, (w * mergeGapRatio * xSc).toInt())
        val merged = mutableListOf<Pair<Int, Int>>()
        for ((s, e) in raw) {
            val maxMergeW = (w * (if (mode == 1) 0.025f else 0.036f) * xSc).toInt()
            if (merged.isNotEmpty() && s - merged.last().second <= mergePx && e - merged.last().first <= maxMergeW) {
                merged[merged.lastIndex] = merged.last().first to e
            } else merged.add(s to e)
        }

        val minW = max(if (mode == 2) 3 else 5, (w * minWFactor * xSc).toInt())
        data class Seg(val x1: Int, val y1: Int, val x2: Int, val y2: Int, val patch: FloatArray)
        val segs = mutableListOf<Seg>()
        for ((s, e) in merged) {
            if (e - s < minW) continue
            var yTop = -1; var yBot = -1; var blank = 0
            for (y in 0 until bh) {
                var has = false
                for (x in s until e) if (isRankInk(px[y * bw + x])) { has = true; break }
                if (has) {
                    if (yTop == -1) yTop = y
                    yBot = y + 1; blank = 0
                } else if (yTop != -1) {
                    blank++
                    if (blank >= 2 && (yBot - yTop) >= 10) break
                }
            }
            if (yTop == -1 || yBot - yTop < 8) continue
            val pw = e - s
            val patch = extractResampledPatch(px, bw, s, e, yTop, yBot)
            if (mode == 1) {
                val by1 = min(h - 1, oy + yBot)
                val by2 = min(h, by1 + max(10, (h * 0.055f).toInt()))
                val bwBody = (e - s).coerceAtLeast(1)
                if (by2 > by1) {
                    val bpx = IntArray(bwBody * (by2 - by1))
                    bmp.getPixels(bpx, 0, bwBody, ox + s, by1, bwBody, by2 - by1)
                    var pwCnt = 0
                    for (c in bpx) {
                        val cr = Color.red(c); val cg = Color.green(c); val cb = Color.blue(c)
                        if (cr > 205 && cg > 205 && cb > 205 && (max(cr, max(cg, cb)) - min(cr, min(cg, cb))) < 22) pwCnt++
                    }
                    if (pwCnt.toFloat() / bpx.size < 0.20f) continue
                }
            }
            segs.add(Seg(ox + s, oy + yTop, ox + e, oy + yBot, patch))
        }
        if (segs.isEmpty()) return emptyList()
        val maxH = segs.maxOf { it.y2 - it.y1 }

        val out = mutableListOf<Triple<Int, String, Float>>()
        for ((idx, sg) in segs.withIndex()) {
            val isRow2Roi = (roi == Layout.LEFT_PLAY_ROW2 || roi == Layout.RIGHT_PLAY_ROW2)
            val minPlayH = if (isRow2Roi) max(12, (h * 0.037f).toInt()) else 12
            if (mode == 1 && (sg.y2 - sg.y1) < max(minPlayH, (maxH * 0.78f).toInt())) continue
            var (rank, score) = matchPatch(sg.patch, minScore)
            val pw = sg.x2 - sg.x1

            // 手牌大小王检测
            if (mode == 0 && idx <= 1) {
                val ly1 = (h * 0.855f).toInt(); val ly2 = (h * 0.940f).toInt().coerceAtMost(h)
                if (ly2 > ly1 && pw > 0) {
                    val lpx = IntArray(pw * (ly2 - ly1))
                    bmp.getPixels(lpx, 0, pw, sg.x1, ly1, pw, ly2 - ly1)
                    var inkN = 0; var redN = 0
                    for (c in lpx) if (isRankInk(c)) { inkN++; if (isRedInk(c)) redN++ }
                    if (inkN.toFloat() / lpx.size > 0.12f) {
                        rank = if (redN > max(4, (inkN - redN) / 3)) "BJ" else "SJ"; score = 0.99f
                    }
                }
            }
            // 对手出牌区大小王检测（防小王被误认成 J）
            if (mode == 1 && rank in listOf("J", "SJ", "BJ", "?") && segs.size <= 2) {
                val ky1 = min(h - 1, sg.y2 + (h * 0.055f).toInt())
                val ky2 = min(h, sg.y2 + (h * 0.115f).toInt())
                if (ky2 > ky1 && pw > 0) {
                    val kpx = IntArray(pw * (ky2 - ky1))
                    bmp.getPixels(kpx, 0, pw, sg.x1, ky1, pw, ky2 - ky1)
                    var inkN = 0; var redN = 0
                    for (c in kpx) if (isRankInk(c)) { inkN++; if (isRedInk(c)) redN++ }
                    if (inkN.toFloat() / kpx.size > 0.12f) {
                        rank = if (redN > max(3, (inkN - redN) / 3)) "BJ" else "SJ"; score = 0.99f
                    }
                }
            }
            out.add(Triple(sg.x1, rank, score))
        }
        // 对手出牌区抗纯白皮肤干扰：只剔除「孤立的」极低分 '?' (<0.28)；若紧贴已识别真牌 (<=0.042W) 则保留 '?' 以触发特效重抓
        if (mode == 1) {
            val adjTol = (w * 0.042f * xSc).toInt()
            val validXs = out.filter { it.second != "?" }.map { it.first }
            out.removeAll { item ->
                item.second == "?" && item.third < 0.28f && validXs.none { vx -> abs(item.first - vx) <= adjTol }
            }
            if (out.size >= 2) {
                val maxGap = (w * 0.065f * xSc).toInt()
                val clusters = mutableListOf<MutableList<Triple<Int, String, Float>>>()
                for (item in out) {
                    if (clusters.isEmpty() || item.first - clusters.last().last().first > maxGap) {
                        clusters.add(mutableListOf(item))
                    } else {
                        clusters.last().add(item)
                    }
                }
                val best = clusters.maxByOrNull { c -> c.count { it.second != "?" } * 10 + c.size } ?: out
                return best.map { it.second }
            }
            return out.map { it.second }
        }
        // 过滤最右端角标残留 '?'
        val gapFactor = if (mode == 0) 0.044f else 0.032f
        while (out.size >= 2 && out.last().second == "?") {
            if (out.last().first - out[out.size - 2].first > (w * gapFactor).toInt() || out.last().third < 0.20f) {
                out.removeAt(out.lastIndex)
            } else break
        }
        return if (mode == 2) out.take(3).map { it.second } else out.map { it.second }
    }

    /** 返回手牌点数、点击中心横坐标及牌顶 y1Norm（优先 YOLO11n，未放入模型时自动回退模板识别） */
    fun recognizeHandCards(bmp: Bitmap): List<DetectedCard> {
        if (yolo.isAvailable()) {
            val h = bmp.height.coerceAtLeast(1).toFloat()
            val dets = yolo.detectHand(bmp)
            if (dets.isNotEmpty()) {
                return dets.map { d -> DetectedCard(d.rank, d.cxNorm, d.y1.toFloat() / h, d.score) }
            }
        }
        val w = bmp.width; val h = bmp.height
        val xSc = Layout.xScale(w, h)
        val roi = Layout.adaptRoi(Layout.HAND_RANK, w, h)
        val ox = (roi.x1 * w).toInt().coerceIn(0, w - 1)
        val oy = (roi.y1 * h).toInt().coerceIn(0, h - 1)
        val bw = ((roi.x2 - roi.x1) * w).toInt().coerceAtLeast(1).coerceAtMost(w - ox)
        val bh = ((roi.y2 - roi.y1) * h).toInt().coerceAtLeast(1).coerceAtMost(h - oy)
        val px = IntArray(bw * bh)
        bmp.getPixels(px, 0, bw, ox, oy, bw, bh)

        val colCnt = IntArray(bw)
        for (x in 0 until bw) {
            var whitePx = 0
            for (y in 0 until bh) {
                val c = px[y * bw + x]
                if ((Color.red(c) + Color.green(c) + Color.blue(c)) / 3 > 195) whitePx++
            }
            if (whitePx.toFloat() / bh > 0.12f) {
                var ink = 0
                for (y in 0 until bh) if (isRankInk(px[y * bw + x])) ink++
                colCnt[x] = ink
            }
        }
        val raw = mutableListOf<Pair<Int, Int>>()
        var inSpan = false; var st = 0
        for (x in 0 until bw) {
            if (colCnt[x] >= 2 && !inSpan) { inSpan = true; st = x }
            else if (colCnt[x] < 2 && inSpan) { inSpan = false; if (x - st >= 3) raw.add(st to x) }
        }
        if (inSpan && bw - st >= 3) raw.add(st to bw)

        val mergePx = max(3, (w * 0.0045f * xSc).toInt())
        val merged = mutableListOf<Pair<Int, Int>>()
        for ((s, e) in raw) {
            if (merged.isNotEmpty() && s - merged.last().second <= mergePx && e - merged.last().first <= (w * 0.036f * xSc).toInt()) {
                merged[merged.lastIndex] = merged.last().first to e
            } else merged.add(s to e)
        }
        val minW = max(5, (w * 0.007f * xSc).toInt())
        val minH = max(8, (h * 0.042f).toInt())
        data class HandCand(val xPx: Int, var card: DetectedCard, var score: Float, val lowInkRatio: Float, val lowRedN: Int, val lowInkN: Int)
        val out = mutableListOf<HandCand>()
        for (pair in merged) {
            val (s, e) = pair
            if (e - s < minW) continue
            var yTop = -1; var yBot = -1; var blank = 0
            for (y in 0 until bh) {
                var has = false
                for (x in s until e) if (isRankInk(px[y * bw + x])) { has = true; break }
                if (has) { if (yTop == -1) yTop = y; yBot = y + 1; blank = 0 }
                else if (yTop != -1) { blank++; if (blank >= 2 && (yBot - yTop) >= 10) break }
            }
            if (yTop == -1 || yBot - yTop < minH) continue
            val pw = e - s
            val patch = extractResampledPatch(px, bw, s, e, yTop, yBot)
            // 残局防误认左右角色米白服饰为手牌：牌面下方 y=0.855~0.940 必须同时满足亮白占比与纯白无偏色占比
            val ly1 = (h * 0.855f).toInt(); val ly2 = (h * 0.940f).toInt().coerceAtMost(h)
            var lowWhiteRatio = 1f; var pureWhiteRatio = 1f; var lowInkN = 0; var lowRedN = 0; var lowTotal = 1
            if (ly2 > ly1 && pw > 0) {
                val lpx = IntArray(pw * (ly2 - ly1))
                bmp.getPixels(lpx, 0, pw, ox + s, ly1, pw, ly2 - ly1)
                lowTotal = lpx.size.coerceAtLeast(1)
                var wN = 0; var pwN = 0
                for (c in lpx) {
                    val cr = Color.red(c); val cg = Color.green(c); val cb = Color.blue(c)
                    if ((cr + cg + cb) / 3 > 190) wN++
                    if (cr > 195 && cg > 195 && cb > 195 && (max(cr, max(cg, cb)) - min(cr, min(cg, cb))) < 28) pwN++
                    if (isRankInk(c)) { lowInkN++; if (isRedInk(c)) lowRedN++ }
                }
                lowWhiteRatio = wN.toFloat() / lowTotal
                pureWhiteRatio = pwN.toFloat() / lowTotal
            }
            if (lowWhiteRatio < 0.25f || pureWhiteRatio < 0.22f) continue

            val (rank, score) = matchPatch(patch, 0.45f, px, bw, s, e, yTop, yBot)
            val cxNorm = ((ox + s) + (ox + e)) / 2f / w
            out.add(HandCand(ox + s, DetectedCard(rank, cxNorm), score, lowInkN.toFloat() / lowTotal, lowRedN, lowInkN))
        }
        // 先选出居中手牌主连续簇（有效点数 + 靠近屏幕水平中心 0.50 加权），再对主簇前 2 张做大小王特判，杜绝右侧服饰误判为小王
        val mainCluster: MutableList<HandCand> = if (out.size >= 2) {
            val maxGap = (w * 0.09f * xSc).toInt()
            val clusters = mutableListOf<MutableList<HandCand>>()
            for (item in out) {
                if (clusters.isEmpty() || item.xPx - clusters.last().last().xPx > maxGap) {
                    clusters.add(mutableListOf(item))
                } else {
                    clusters.last().add(item)
                }
            }
            clusters.maxByOrNull { cl ->
                val validN = cl.count { it.card.rank != "?" }
                var minCenterDist = 1f; for (it in cl) { val d = abs(it.card.cxNorm - 0.50f); if (d < minCenterDist) minCenterDist = d }
                val centerBonus = if (minCenterDist <= 0.14f) 25f else -20f * minCenterDist
                validN * 10f + cl.size * 2f + centerBonus
            } ?: out
        } else out

        for (i in 0 until min(2, mainCluster.size)) {
            val item = mainCluster[i]
            if (item.card.rank in listOf("J", "SJ", "BJ", "?") && item.lowInkRatio > 0.12f) {
                val jRank = if (item.lowRedN > max(4, (item.lowInkN - item.lowRedN) / 3)) "BJ" else "SJ"
                item.card = item.card.copy(rank = jRank)
                item.score = 0.99f
            }
        }
        while (mainCluster.size >= 2 && mainCluster.last().card.rank == "?") {
            if (mainCluster.last().xPx - mainCluster[mainCluster.size - 2].xPx > (w * 0.044f).toInt() || mainCluster.last().score < 0.20f) {
                mainCluster.removeAt(mainCluster.lastIndex)
            } else break
        }
        return mainCluster.map { it.card }
    }

    /** 计算手牌上方 y=0.662~0.684（远离未抬牌顶边 y=0.700）的纯白牌面像素占比 */
    fun cardTopWhiteRatio(bmp: Bitmap, cxNorm: Float): Float {
        val w = bmp.width; val h = bmp.height
        val cx = (cxNorm * w).toInt().coerceIn(4, w - 5)
        val y1 = (h * 0.662f).toInt(); val y2 = (h * 0.684f).toInt().coerceAtLeast(y1 + 1)
        val sw = 9; val sh = y2 - y1
        val px = IntArray(sw * sh)
        bmp.getPixels(px, 0, sw, cx - 4, y1, sw, sh)
        var pureWhite = 0
        for (c in px) {
            val r = Color.red(c); val g = Color.green(c); val b = Color.blue(c)
            val mx = max(r, max(g, b)); val mn = min(r, min(g, b))
            if (r > 210 && g > 210 && b > 210 && (mx - mn) < 18) pureWhite++
        }
        return pureWhite.toFloat() / px.size
    }

    fun isCardRaised(bmp: Bitmap, cxNorm: Float): Boolean = cardTopWhiteRatio(bmp, cxNorm) > 0.35f

    /**
     * 同步 PC v65.7 实测标定抬牌检测（bbox.y1 75分位基准 - 0.015，兜底 0.715）：
     * 直接对比每张牌的实测顶边 y1Norm，彻底根除传统白条右溢导致的 4->6->6 选牌滚雪球。
     * 无 y1Norm（模板回退）时自动回退白条判定。
     */
    fun computeRaisedFixPoints(
        bmp: Bitmap,
        handCards: List<DetectedCard>,
        needByRank: Map<String, Int>,
        handTapY: Float = 0.84f
    ): List<Pair<Float, Float>> {
        val y1Norms = handCards.mapNotNull { if (it.y1Norm > 0.01f) it.y1Norm else null }.sorted()
        var yDownNorm = if (y1Norms.size >= 2) {
            y1Norms[min(y1Norms.size - 1, (y1Norms.size * 0.75f).toInt())]
        } else 0.715f
        if (yDownNorm < 0.700f) yDownNorm = 0.715f
        val raisedYThr = yDownNorm - 0.015f

        val byRank = handCards.indices.groupBy { handCards[it].rank }
        val fixPts = ArrayList<Pair<Float, Float>>()
        for ((rank, idxs) in byRank) {
            val need = needByRank[rank] ?: 0
            val raised = ArrayList<Int>()
            val down = ArrayList<Int>()
            for (idx in idxs) {
                val card = handCards[idx]
                val isUp = if (card.y1Norm > 0.01f) {
                    card.y1Norm <= raisedYThr
                } else {
                    cardTopWhiteRatio(bmp, card.cxNorm) > 0.35f
                }
                if (isUp) raised.add(idx) else down.add(idx)
            }
            if (raised.size < need) {
                for (i in down.take(need - raised.size)) fixPts.add(handCards[i].cxNorm to handTapY)
            } else if (raised.size > need) {
                for (i in raised.takeLast(raised.size - need)) fixPts.add(handCards[i].cxNorm to handTapY)
            }
        }
        fixPts.sortBy { it.first }
        return fixPts
    }

    fun recognizeHand(bmp: Bitmap): List<String> = recognizeHandCards(bmp).map { it.rank }
    fun recognizePlayed(bmp: Bitmap, roi: Roi): List<String> {
        if (yolo.isAvailable()) {
            val isLeft = (roi == Layout.LEFT_PLAY)
            val yRanks = yolo.detectPlayed(bmp, isLeft)
            if (yRanks.isEmpty() || CardRules.classifyMove(yRanks) != null) {
                return yRanks
            }
            // YOLO 偶发超长折行漏框导致非合法牌型时，尝试模板兜底；仅当模板无 '?' 且为合法牌型才采纳
            val tplFallback = recognizePlayedTemplate(bmp, roi)
            if (tplFallback.isNotEmpty() && "?" !in tplFallback && CardRules.classifyMove(tplFallback) != null) {
                return tplFallback
            }
            return yRanks
        }
        return recognizePlayedTemplate(bmp, roi)
    }

    private fun recognizePlayedTemplate(bmp: Bitmap, roi: Roi): List<String> {
        val row1 = segmentAndRecognize(bmp, roi, 0.0034f, 0.005f, 0.38f, 1)
        // 超过 7 张的大牌型（如 12 张三飞机 333444555789、长顺子/连对）可能折行显示，自动补扫第二排
        if (row1.size >= 7) {
            val row2Roi = when (roi) {
                Layout.LEFT_PLAY -> Layout.LEFT_PLAY_ROW2
                Layout.RIGHT_PLAY -> Layout.RIGHT_PLAY_ROW2
                else -> null
            }
            if (row2Roi != null) {
                val row2 = segmentAndRecognize(bmp, row2Roi, 0.0034f, 0.005f, 0.42f, 1).filter { it != "?" }
                if (row2.isNotEmpty()) return row1 + row2
            }
        }
        return row1
    }
    /** 精准识别左上角 3 张地主明底牌（3 个固定槽位 + 放宽小字红黑墨水阈值 + 竖排大小王纵横比检测） */
    fun recognizeBottomCards(bmp: Bitmap): List<String> {
        if (bmp.width.toFloat()/bmp.height in 2.1f..2.3f) return signals.bottom(normalized(bmp,46))
        val w = bmp.width; val h = bmp.height
        val y1 = (0.015f * h).toInt().coerceIn(0, h - 1)
        val y2 = (0.084f * h).toInt().coerceIn(y1 + 4, h)
        val sh = y2 - y1
        val topH = (sh * 0.56f).toInt().coerceAtLeast(6)
        val slots = listOf(0.273f to 0.291f, 0.293f to 0.311f, 0.312f to 0.330f)
        val res = mutableListOf<String>()

        for ((rx1, rx2) in slots) {
            val sx1 = (Layout.adaptX(rx1, w, h) * w).toInt().coerceIn(0, w - 1)
            val sx2 = (Layout.adaptX(rx2, w, h) * w).toInt().coerceIn(sx1 + 2, w)
            val sw = sx2 - sx1
            val px = IntArray(sw * sh)
            bmp.getPixels(px, 0, sw, sx1, y1, sw, sh)

            // 确认是亮白小牌面（叫地主前底牌背朝上为深蓝/暗色）
            var whiteN = 0
            var fMinX = sw; var fMaxX = -1; var fMinY = sh; var fMaxY = -1
            var tMinX = sw; var tMaxX = -1; var tMinY = topH; var tMaxY = -1
            var redN = 0; var blkN = 0
            val inkMask = BooleanArray(sw * sh)

            for (yy in 0 until sh) {
                val off = yy * sw
                for (xx in 0 until sw) {
                    val c = px[off + xx]
                    val r = Color.red(c); val g = Color.green(c); val b = Color.blue(c)
                    if ((r + g + b) / 3 > 195) whiteN++
                    val isBlk = r < 145 && g < 145 && b < 145 && abs(r - b) < 40
                    val isRed = r > 125 && (r - g) > 40 && (r - b) > 40 && g < 140
                    if (isBlk || isRed) {
                        inkMask[off + xx] = true
                        if (isRed) redN++ else blkN++
                        if (xx < fMinX) fMinX = xx; if (xx > fMaxX) fMaxX = xx
                        if (yy < fMinY) fMinY = yy; if (yy > fMaxY) fMaxY = yy
                        if (yy < topH) {
                            if (xx < tMinX) tMinX = xx; if (xx > tMaxX) tMaxX = xx
                            if (yy < tMinY) tMinY = yy; if (yy > tMaxY) tMaxY = yy
                        }
                    }
                }
            }
            if (whiteN.toFloat() / px.size < 0.35f || fMaxX < fMinX || fMaxY < fMinY) continue
            val fw = fMaxX - fMinX + 1; val fh = fMaxY - fMinY + 1
            // 竖排 JOKER 极细长（高宽比 >= 3.3），红为大王、黑为小王
            if (fh >= (0.048f * h).toInt() && fh.toFloat() / fw.coerceAtLeast(1) >= 3.3f) {
                res.add(if (redN > blkN) "BJ" else "SJ")
                continue
            }
            if (tMaxX < tMinX || tMaxY < tMinY) continue
            val pw = tMaxX - tMinX + 1; val ph = tMaxY - tMinY + 1
            if (pw < 3 || ph < 6) continue

            // 对放宽后的二值墨水做平滑区域重采样再模板匹配
            val patch = FloatArray(tplW * tplH)
            for (ty in 0 until tplH) {
                val iy0 = (tMinY + ty * ph / tplH).coerceIn(tMinY, tMaxY)
                val iy1 = (tMinY + (ty + 1) * ph / tplH + 1).coerceIn(iy0 + 1, tMaxY + 1)
                for (tx in 0 until tplW) {
                    val ix0 = (tMinX + tx * pw / tplW).coerceIn(tMinX, tMaxX)
                    val ix1 = (tMinX + (tx + 1) * pw / tplW + 1).coerceIn(ix0 + 1, tMaxX + 1)
                    var sum = 0f; var cnt = 0
                    for (yy in iy0 until iy1) for (xx in ix0 until ix1) {
                        if (inkMask[yy * sw + xx]) sum += 1f
                        cnt++
                    }
                    patch[ty * tplW + tx] = if (cnt > 0) sum / cnt else 0f
                }
            }
            val (rank, _) = matchPatch(patch, 0.32f)
            if (rank != "?") res.add(rank)
        }
        return res
    }

    fun recognizeTopCounter(bmp: Bitmap): Map<String, Int>? {
        val w = bmp.width; val h = bmp.height
        // 亮度门槛：无记牌器或被遮挡时直接返回 null，防止读出乱码
        val sx1 = (Layout.adaptX(0.350f, w, h) * w).toInt().coerceIn(0, w - 1)
        val sx2 = (Layout.adaptX(0.725f, w, h) * w).toInt().coerceIn(sx1 + 1, w)
        val sy1 = (0.052f * h).toInt().coerceIn(0, h - 1)
        val sy2 = (0.082f * h).toInt().coerceIn(sy1 + 1, h)
        val spx = IntArray((sx2 - sx1) * (sy2 - sy1))
        bmp.getPixels(spx, 0, sx2 - sx1, sx1, sy1, sx2 - sx1, sy2 - sy1)
        var sumG = 0L
        for (c in spx) sumG += (Color.red(c) * 299 + Color.green(c) * 587 + Color.blue(c) * 114) / 1000
        if (spx.isEmpty() || sumG.toFloat() / spx.size < 165f) return null

        fun pct90(arr: FloatArray): Float {
            val cp = arr.copyOf()
            cp.sort()
            return cp[((cp.size - 1) * 0.90f).toInt().coerceIn(0, cp.size - 1)]
        }

        val y1 = (0.053f * h + 0.5f).toInt(); val y2 = (0.081f * h + 0.5f).toInt()
        val xSc = Layout.xScale(w, h)
        val halfW = max(4, (0.0068f * w * xSc + 0.5f).toInt())
        val res = mutableMapOf<String, Int>()
        for (i in counterRanks.indices) {
            val cx = (Layout.adaptX(counterCenters[i], w, h) * w + 0.5f).toInt()
            val x1 = max(0, cx - halfW); val x2 = min(w, cx + halfW)
            val cw = x2 - x1; val ch = y2 - y1
            if (cw <= 0 || ch <= 0) return null
            val px = IntArray(cw * ch)
            bmp.getPixels(px, 0, cw, x1, y1, cw, ch)
            // 同步 PC v65.22：逐格动态 90 分位背景色（抗护眼模式/亮度差异），不再硬编码 235
            val rArr = FloatArray(px.size); val gArr = FloatArray(px.size); val bArr = FloatArray(px.size)
            for (k in px.indices) {
                val c = px[k]
                rArr[k] = Color.red(c).toFloat(); gArr[k] = Color.green(c).toFloat(); bArr[k] = Color.blue(c).toFloat()
            }
            val bgR = pct90(rArr); val bgG = pct90(gArr); val bgB = pct90(bArr)
            val dist = FloatArray(px.size)
            var dmax = 0f
            for (k in px.indices) {
                val dr = rArr[k] - bgR; val dg = gArr[k] - bgG; val db = bArr[k] - bgB
                val d = sqrt(dr * dr + dg * dg + db * db)
                dist[k] = d; if (d > dmax) dmax = d
            }
            if (dmax < 15f) { res[counterRanks[i]] = 0; continue }
            var minX = cw; var maxX = -1; var minY = ch; var maxY = -1
            for (y in 0 until ch) for (x in 0 until cw) {
                if (dist[y * cw + x] / dmax > 0.412f) {
                    if (x < minX) minX = x; if (x > maxX) maxX = x
                    if (y < minY) minY = y; if (y > maxY) maxY = y
                }
            }
            if (maxX < minX || maxY < minY) { res[counterRanks[i]] = 0; continue }
            val pw = maxX - minX + 1; val ph = maxY - minY + 1
            // 区域平均缩放（对齐 OpenCV INTER_AREA，防止细笔画丢帧）
            val g = FloatArray(140)
            for (ty in 0 until 14) {
                val iy0 = (minY + ty * ph / 14).coerceIn(minY, maxY)
                val iy1 = (minY + (ty + 1) * ph / 14 + 1).coerceIn(iy0 + 1, maxY + 1)
                for (tx in 0 until 10) {
                    val ix0 = (minX + tx * pw / 10).coerceIn(minX, maxX)
                    val ix1 = (minX + (tx + 1) * pw / 10 + 1).coerceIn(ix0 + 1, maxX + 1)
                    var sum = 0f; var cnt = 0
                    for (yy in iy0 until iy1) for (xx in ix0 until ix1) {
                        sum += dist[yy * cw + xx] / dmax
                        cnt++
                    }
                    g[ty * 10 + tx] = if (cnt > 0) sum / cnt else 0f
                }
            }
            var bestD = 0; var bestS = -1f
            for ((d, tpl) in counterTpls) {
                if (counterRanks[i] in listOf("BJ", "SJ") && d > 1) continue
                val s = ncc(g, tpl)
                if (s > bestS) { bestS = s; bestD = d }
            }
            res[counterRanks[i]] = bestD
        }
        val total = res.values.sum()
        return if (total in 1..37) res else null
    }

    /** 精准定位左右对手蓝框/红框(≤2张报警)余牌徽章，连续灰度模板匹配(防1280p把0认成8) + 唯一合法解交叉校验 */
    fun recognizeOpponentCounts(bmp: Bitmap, totalOutside: Int?): Pair<Int?, Int?> {
        fun percentile(arr: FloatArray, pct: Float): Float {
            if (arr.isEmpty()) return 0f
            val cp = arr.copyOf()
            cp.sort()
            val idx = ((cp.size - 1) * pct).toInt().coerceIn(0, cp.size - 1)
            return cp[idx]
        }

        fun readOne(roi: Roi): Pair<Int?, Float> {
            val w = bmp.width; val h = bmp.height
            val xSc = Layout.xScale(w, h)
            val r = Layout.adaptRoi(roi, w, h)
            val x1 = (r.x1 * w).toInt().coerceIn(0, w - 1)
            val y1 = (r.y1 * h).toInt().coerceIn(0, h - 1)
            val cw = ((r.x2 - r.x1) * w).toInt().coerceAtLeast(1).coerceAtMost(w - x1)
            val ch = ((r.y2 - r.y1) * h).toInt().coerceAtLeast(1).coerceAtMost(h - y1)
            if (ch < 12 || cw < 18) return null to 0f
            val px = IntArray(cw * ch)
            bmp.getPixels(px, 0, cw, x1, y1, cw, ch)

            val rArr = FloatArray(cw * ch)
            val gArr = FloatArray(cw * ch)
            val bArr = FloatArray(cw * ch)
            val lum = FloatArray(cw * ch)
            for (i in px.indices) {
                val c = px[i]
                val rr = Color.red(c).toFloat()
                val gg = Color.green(c).toFloat()
                val bb = Color.blue(c).toFloat()
                rArr[i] = rr; gArr[i] = gg; bArr[i] = bb
                lum[i] = 0.299f * rr + 0.587f * gg + 0.114f * bb
            }

            val midY1 = (ch * 0.20f).toInt().coerceIn(1, ch - 2)
            val midY2 = (ch * 0.82f).toInt().coerceIn(midY1 + 1, ch - 1)
            val midH = (midY2 - midY1).coerceAtLeast(1)
            val bw = max(14, (0.0195f * w * xSc + 0.5f).toInt()).coerceAtMost(cw - 1)

            var bestBx = -1
            var bestBoxScore = -1e9f
            var bestMode = "blue"
            for (bx in 0 until (cw - bw)) {
                val inX1 = bx + 3; val inX2 = bx + bw - 3
                if (inX2 <= inX1) continue
                val inrL = FloatArray(midH * (inX2 - inX1))
                var k = 0; var blueN = 0; var redN = 0; var rbDiffSum = 0f
                for (y in midY1 until midY2) {
                    val rowOff = y * cw
                    for (x in inX1 until inX2) {
                        val idx = rowOff + x
                        inrL[k++] = lum[idx]
                        val rr = rArr[idx]; val gg = gArr[idx]; val bb = bArr[idx]
                        rbDiffSum += (rr - bb)
                        if (bb > 110f && (bb - rr) > 18f) blueN++
                        if (rr > 145f && (rr - bb) > 15f && (rr - gg) > 15f) redN++
                    }
                }
                val medL = percentile(inrL, 0.50f)
                if (medL < 65f || medL > 248f) continue
                val bThr = if (medL <= 175f) max(122f, min(152f, medL + 22f)) else 198f

                var lb0 = 0; var lb1 = 0; var rb0 = 0; var rb1 = 0
                for (y in midY1 until midY2) {
                    val rowOff = y * cw
                    if (lum[rowOff + bx] > bThr) lb0++
                    if (lum[rowOff + bx + 1] > bThr) lb1++
                    if (lum[rowOff + bx + bw - 1] > bThr) rb0++
                    if (lum[rowOff + bx + bw - 2] > bThr) rb1++
                }
                val lb = max(lb0, lb1).toFloat() / midH
                if (lb < 0.50f) continue
                val rb = max(rb0, rb1).toFloat() / midH

                val fill = max(blueN, redN).toFloat() / inrL.size.coerceAtLeast(1)
                // 同步 PC v65.22：<=2 张报警闪烁浅粉白底模式
                val paleAlert = (medL > 205f) && (rb >= 0.50f) &&
                    (rbDiffSum / inrL.size.coerceAtLeast(1) >= 2.0f) &&
                    (medL - percentile(inrL, 0.04f) >= 35f)
                if (fill < 0.55f && !paleAlert) continue

                var botB = 0f
                val bxInnerW = ((bx + bw - 2) - (bx + 2)).coerceAtLeast(1)
                for (y in midY2 until ch) {
                    var cnt = 0
                    val rowOff = y * cw
                    for (x in (bx + 2) until (bx + bw - 2)) if (lum[rowOff + x] > bThr) cnt++
                    val frac = cnt.toFloat() / bxInnerW
                    if (frac > botB) botB = frac
                }
                if (botB < 0.38f && fill < 0.85f && !paleAlert) continue

                val hiL = percentile(inrL, 0.96f)
                if (!paleAlert && hiL - medL < 25f) continue

                val sc = (lb + rb + botB) * 20f + (if (paleAlert) 0.90f else fill) * 60f
                if (sc > bestBoxScore) {
                    bestBoxScore = sc
                    bestBx = bx
                    bestMode = if (paleAlert) "pale" else if (redN > blueN) "red" else "blue"
                }
            }
            if (bestBx < 0) return null to 0f

            val padX = max(2, (bw * 0.12f).toInt())
            val padY = max(3, (ch * 0.22f).toInt())
            val sx1 = (bestBx + padX).coerceIn(0, cw - 1)
            val sx2 = (bestBx + bw - padX).coerceIn(sx1 + 1, cw)
            val sy1 = padY.coerceIn(0, ch - 1)
            val sy2 = (ch - padY).coerceIn(sy1 + 1, ch)
            val sw = sx2 - sx1; val sh = sy2 - sy1
            val subL = FloatArray(sw * sh)
            var p = 0
            for (y in sy1 until sy2) {
                val rowOff = y * cw
                for (x in sx1 until sx2) subL[p++] = lum[rowOff + x]
            }
            val norm: FloatArray
            val fg: BooleanArray
            if (bestMode == "pale") {
                // 浅粉闪烁报警框：从外框做 4-邻域 BFS 泛洪，剩余内部即为数字前景（等价于 PC cv2.floodFill）
                val medSub = percentile(subL, 0.50f)
                val pw2 = sw + 2; val ph2 = sh + 2
                val state = IntArray(pw2 * ph2) // 0=bg, 1=outline, 2=flooded
                for (y in 0 until sh) for (x in 0 until sw) {
                    if (subL[y * sw + x] < medSub - 22f) state[(y + 1) * pw2 + (x + 1)] = 1
                }
                val q = IntArray(pw2 * ph2)
                var qh = 0; var qt = 0
                state[0] = 2; q[qt++] = 0
                while (qh < qt) {
                    val cur = q[qh++]
                    val cy = cur / pw2; val cx2 = cur % pw2
                    if (cx2 > 0 && state[cur - 1] == 0) { state[cur - 1] = 2; q[qt++] = cur - 1 }
                    if (cx2 + 1 < pw2 && state[cur + 1] == 0) { state[cur + 1] = 2; q[qt++] = cur + 1 }
                    if (cy > 0 && state[cur - pw2] == 0) { state[cur - pw2] = 2; q[qt++] = cur - pw2 }
                    if (cy + 1 < ph2 && state[cur + pw2] == 0) { state[cur + pw2] = 2; q[qt++] = cur + pw2 }
                }
                norm = FloatArray(sw * sh) { i ->
                    val y = i / sw; val x = i % sw
                    if (state[(y + 1) * pw2 + (x + 1)] != 2) 1f else 0f
                }
                fg = BooleanArray(sw * sh) { i -> norm[i] > 0.5f }
            } else {
                val lo = percentile(subL, 0.25f)
                val hi = percentile(subL, 0.97f)
                if (hi - lo < 25f) return null to 0f
                val invSpan = 1f / (hi - lo)
                norm = FloatArray(sw * sh) { i -> ((subL[i] - lo) * invSpan).coerceIn(0f, 1f) }
                fg = BooleanArray(sw * sh) { i -> norm[i] > 0.54f }
            }

            val cs = IntArray(sw)
            for (x in 0 until sw) for (y in 0 until sh) if (fg[y * sw + x]) cs[x]++
            val spans = mutableListOf<Pair<Int, Int>>()
            var inB = false; var st = 0
            for (x in 0 until sw) {
                if (cs[x] >= 2 && !inB) { inB = true; st = x }
                else if (cs[x] < 2 && inB) { inB = false; if (x - st >= 2) spans.add(st to x) }
            }
            if (inB && sw - st >= 2) spans.add(st to sw)
            if (spans.isEmpty()) return null to 0f

            val sb = StringBuilder()
            var minConf = 1f
            for ((s, e) in spans.take(2)) {
                var yt = sh; var yb = -1
                for (y in 0 until sh) for (x in s until e) if (fg[y * sw + x]) {
                    if (y < yt) yt = y; if (y > yb) yb = y
                }
                if (yb < yt) continue
                val dh = yb - yt + 1; val dw = e - s
                if (dh < max(5, (sh * 0.42f).toInt())) continue

                val g = FloatArray(140)
                for (ty in 0 until 14) {
                    val iy0 = (yt + ty * dh / 14).coerceIn(yt, yb)
                    val iy1 = (yt + (ty + 1) * dh / 14 + 1).coerceIn(iy0 + 1, yb + 1)
                    for (tx in 0 until 10) {
                        val ix0 = (s + tx * dw / 10).coerceIn(s, e - 1)
                        val ix1 = (s + (tx + 1) * dw / 10 + 1).coerceIn(ix0 + 1, e)
                        var sum = 0f; var cnt = 0
                        for (yy in iy0 until iy1) for (xx in ix0 until ix1) {
                            sum += norm[yy * sw + xx]
                            cnt++
                        }
                        g[ty * 10 + tx] = if (cnt > 0) sum / cnt else 0f
                    }
                }
                var bestD = 0; var bestS = -1f
                val scoresMap = HashMap<Int, Float>()
                for ((d, tpl) in badgeTpls) {
                    var sc = ncc(g, tpl)
                    if (d == 1 && dh.toFloat() / dw.toFloat() >= 2.0f) sc += 0.15f
                    scoresMap[d] = sc
                    if (sc > bestS) { bestS = sc; bestD = d }
                }
                // 同步 PC v65.22：0 与 8 中心孔洞防混淆（防 10->18 / 20->28）
                if (bestD == 0 || bestD == 8) {
                    var holeSum = 0f; var holeCnt = 0
                    for (yy in 5 until 9) for (xx in 4 until 6) { holeSum += g[yy * 10 + xx]; holeCnt++ }
                    var ringSum = 0f; var ringCnt = 0
                    for (yy in listOf(1, 2, 11, 12)) for (xx in 3 until 7) { ringSum += g[yy * 10 + xx]; ringCnt++ }
                    val hole = (holeSum / holeCnt) * 255f
                    val ring = (ringSum / ringCnt) * 255f
                    if (ring - hole > 120f && hole < 60f) {
                        bestD = 0
                        bestS = max(bestS, (scoresMap[0] ?: 0f) + 0.20f)
                    }
                }
                sb.append(bestD)
                if (bestS < minConf) minConf = bestS
            }
            val v = sb.toString().toIntOrNull()
            return if (v != null && v in 1..20) (v to minConf) else (null to 0f)
        }

        val (lRaw, lConf) = readOne(Layout.COUNT_LEFT)
        val (rRaw, rConf) = readOne(Layout.COUNT_RIGHT)
        var l = lRaw; var r = rRaw
        if (totalOutside != null && totalOutside in 2..37) {
            if (l != null && r == null && (totalOutside - l) in 1..20) r = totalOutside - l
            else if (r != null && l == null && (totalOutside - r) in 1..20) l = totalOutside - r
            else if (l != null && r != null && (l + r) != totalOutside) {
                val canFixL = (totalOutside - r) in 1..20
                val canFixR = (totalOutside - l) in 1..20
                when {
                    canFixR && !canFixL -> r = totalOutside - l
                    canFixL && !canFixR -> l = totalOutside - r
                    canFixL && lConf < 0.72f && rConf >= lConf -> l = totalOutside - r
                    canFixR && rConf < 0.72f && lConf > rConf -> r = totalOutside - l
                }
            }
        }
        return l to r
    }

    // =========================================================================
    // 局末自动续局 / 胜负判定 / 大厅回房 / 画面静止指纹（100% 对齐 PC v65.20）
    // =========================================================================

    private fun darkGrayRatio(bmp: Bitmap, roi: Roi): Float {
        val w = bmp.width; val h = bmp.height
        val r = Layout.adaptRoi(roi, w, h)
        val x1 = (r.x1 * w).toInt().coerceIn(0, w - 1)
        val y1 = (r.y1 * h).toInt().coerceIn(0, h - 1)
        val bw = ((r.x2 - r.x1) * w).toInt().coerceAtLeast(1).coerceAtMost(w - x1)
        val bh = ((r.y2 - r.y1) * h).toInt().coerceAtLeast(1).coerceAtMost(h - y1)
        val px = IntArray(bw * bh)
        bmp.getPixels(px, 0, bw, x1, y1, bw, bh)
        var dark = 0
        for (c in px) {
            val lum = (Color.red(c) * 299 + Color.green(c) * 587 + Color.blue(c) * 114) / 1000
            if (lum < 110) dark++
        }
        return dark.toFloat() / px.size
    }

    private fun hsvBoxRatio(
        bmp: Bitmap,
        x1N: Float, y1N: Float, x2N: Float, y2N: Float,
        hLoDeg: Float, hHiDeg: Float, sMin: Float, vMin: Float
    ): Float {
        val w = bmp.width; val h = bmp.height
        val ax1 = Layout.adaptX(x1N, w, h)
        val ax2 = Layout.adaptX(x2N, w, h)
        val x1 = (ax1 * w).toInt().coerceIn(0, w - 1)
        val y1 = (y1N * h).toInt().coerceIn(0, h - 1)
        val bw = ((ax2 - ax1) * w).toInt().coerceAtLeast(1).coerceAtMost(w - x1)
        val bh = ((y2N - y1N) * h).toInt().coerceAtLeast(1).coerceAtMost(h - y1)
        val px = IntArray(bw * bh)
        bmp.getPixels(px, 0, bw, x1, y1, bw, bh)
        val hsv = FloatArray(3)
        var hit = 0
        for (c in px) {
            Color.RGBToHSV(Color.red(c), Color.green(c), Color.blue(c), hsv)
            if (hsv[0] in hLoDeg..hHiDeg && hsv[1] >= sMin && hsv[2] >= vMin) hit++
        }
        return hit.toFloat() / px.size
    }

    /** 严格识别连胜展示页 / 普通结算页（同步 PC v65.20，绝不误触分享/退出） */
    fun detectSettlementAction(bmp: Bitmap): Pair<String, Roi>? {
        if (isMyTurn(bmp).first) return null
        if (yellowRatio(bmp, Layout.BTN_SETTLE_FAR_RIGHT) < 0.55f) return null
        if (hsvRatio(bmp, Layout.BTN_SETTLE_MID_RIGHT) { _, s, v -> s < 0.30f && v > 0.82f } < 0.55f) return null
        val darkFr = darkGrayRatio(bmp, Layout.BTN_SETTLE_FAR_RIGHT)
        if (darkFr !in 0.03f..0.35f) return null
        val gap2White = hsvRatio(bmp, Roi(0.788f, 0.896f, 0.815f, 0.946f)) { _, s, v -> s < 0.30f && v > 0.82f }
        if (gap2White > 0.45f) return null
        val streakWhite = hsvRatio(bmp, Layout.BTN_STREAK_AGAIN) { _, s, v -> s < 0.30f && v > 0.82f }
        if (streakWhite > 0.55f) {
            val gap1White = hsvRatio(bmp, Roi(0.625f, 0.896f, 0.662f, 0.946f)) { _, s, v -> s < 0.30f && v > 0.82f }
            if (gap1White > 0.35f) return null
            return "连胜页·再来一局" to Layout.BTN_STREAK_AGAIN
        }
        return "结算页·继续游戏" to Layout.BTN_SETTLE_FAR_RIGHT
    }

    /** 识别结算页胜负（连胜页必 win；普通结算页左上角横幅暖红橙占比 >= 0.15 为 win） */
    fun detectSettlementResult(bmp: Bitmap, settleLabel: String): String {
        if ("连胜" in settleLabel) return "win"
        val r1 = hsvBoxRatio(bmp, 0.045f, 0.025f, 0.195f, 0.115f, 0f, 50f, 0.43f, 0.58f)
        val r2 = hsvBoxRatio(bmp, 0.045f, 0.025f, 0.195f, 0.115f, 324f, 360f, 0.43f, 0.58f)
        return if ((r1 + r2) >= 0.15f) "win" else "lose"
    }

    /** 识别选区开始页 / 王者主大厅 / 斗地主排位赛大厅，返回 (actionId, (cx, cy), desc) */
    fun detectLobbyAction(bmp: Bitmap, inGame: Boolean = false): Triple<String, Pair<Float, Float>, String>? {
        var whites = 0
        for (i in 0..9) for (j in 0..9)
            if (FrameSignals.light(bmp.getPixel(bmp.width*(2*i+1)/20,bmp.height*(2*j+1)/20))>235) whites++
        val white = whites / 100f
        if (white > .72f) {
            val p = normalized(bmp)
            if (FrameSignals.whitePage(p)) {
                return if (FrameSignals.hasQr(p,1024,460))
                    Triple("qr",0f to 0f,"请手动扫码登录") else null
            }
        }
        // 1. 选区「开始游戏」页
        val stGld = hsvBoxRatio(bmp, 0.40f, 0.73f, 0.60f, 0.83f, 30f, 64f, 0.24f, 0.47f)
        val stExt = hsvBoxRatio(bmp, 0.895f, 0.015f, 0.942f, 0.065f, 190f, 244f, 0.24f, 0.35f)
        if (stGld >= 0.48f && stExt >= 0.70f) {
            return Triple("start_game", 0.500f to 0.780f, "选区页 -> 点击「开始游戏」")
        }
        // 2. 王者荣耀主大厅（亮顶 + 金色横幅）
        val w = bmp.width; val h = bmp.height
        val topPx = IntArray(max(1, ((w * 0.83f).toInt()) * max(1, (h * 0.07f).toInt())))
        val tw = ((w * 0.83f).toInt()).coerceIn(1, w - 1)
        val th = ((h * 0.07f).toInt()).coerceIn(1, h - 1)
        bmp.getPixels(topPx, 0, tw, (w * 0.05f).toInt(), (h * 0.02f).toInt(), tw, th)
        var sumV = 0L
        for (i in 0 until tw * th step 4) {
            val c = topPx[i]
            sumV += max(Color.red(c), max(Color.green(c), Color.blue(c)))
        }
        val topV = sumV.toFloat() / max(1, (tw * th + 3) / 4)
        val lobBar = hsvBoxRatio(bmp, 0.36f, 0.70f, 0.64f, 0.81f, 28f, 68f, 0.25f, 0.47f)
        if (!inGame && topV < 68f && hsvBoxRatio(bmp,.1f,.91f,.85f,.98f,0f,360f,0f,.40f)<.22f) {
            FrameSignals.popup(normalized(bmp))?.let { return Triple("popup",it,"关闭活动弹窗") }
        }
        if (topV >= 70f && lobBar >= .35f) {
            signals.rightEntry(normalized(bmp))?.let { return Triple("main_lobby_ddz",it,"右侧王者斗地主") }
            val icoRed = hsvBoxRatio(bmp, 0.242f, 0.585f, 0.298f, 0.675f, 0f, 44f, 0.43f, 0.55f) +
                hsvBoxRatio(bmp, 0.242f, 0.585f, 0.298f, 0.675f, 330f, 360f, 0.43f, 0.55f)
            val icoGrn = hsvBoxRatio(bmp, 0.242f, 0.585f, 0.298f, 0.675f, 100f, 190f, 0.31f, 0.43f)
            if (icoRed >= 0.20f && icoGrn < 0.08f) {
                return Triple("main_lobby_ddz", Layout.adaptX(0.310f, w, h) to 0.645f, "王者主大厅 -> 进入「王者斗地主」")
            }
            if (icoGrn >= 0.12f) {
                return Triple("main_lobby_swap", Layout.adaptX(0.223f, w, h) to 0.654f, "王者主大厅 -> 切换至斗地主")
            }
        }
        // 3. 斗地主排位赛大厅（右下橙金「开始匹配」+ 右上蓝色「5v5排位」）
        val ddzBtn = hsvBoxRatio(bmp, 0.78f, 0.86f, 0.94f, 0.95f, 16f, 56f, 0.51f, 0.66f)
        val ddz5v5 = hsvBoxRatio(bmp, 0.855f, 0.02f, 0.94f, 0.08f, 190f, 236f, 0.35f, 0.58f)
        if (ddzBtn >= 0.42f && ddz5v5 >= 0.55f) {
            return Triple("ddz_lobby", Layout.adaptX(0.860f, w, h) to 0.905f, "斗地主大厅 -> 点击「开始匹配」")
        }
        return null
    }

    /** 16x9 极速画面亮度指纹（供卡死看门狗判断画面是否长时间静止） */
    fun frameSignature(bmp: Bitmap): IntArray {
        val gw = 16; val gh = 9
        val out = IntArray(gw * gh)
        val w = bmp.width; val h = bmp.height
        if (w <= 0 || h <= 0) return out
        for (gy in 0 until gh) {
            val y = ((gy + 0.5f) * h / gh).toInt().coerceIn(0, h - 1)
            for (gx in 0 until gw) {
                val x = ((gx + 0.5f) * w / gw).toInt().coerceIn(0, w - 1)
                val c = bmp.getPixel(x, y)
                out[gy * gw + gx] = (Color.red(c) + Color.green(c) + Color.blue(c)) / 3
            }
        }
        return out
    }
}
