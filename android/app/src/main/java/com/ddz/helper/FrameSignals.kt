package com.ddz.helper

import java.io.DataInputStream
import java.io.InputStream
import kotlin.math.*

/** 只处理像素。固定槽位使用与 PC 相同的 1024 × 460 坐标。 */
internal class FrameSignals(input: InputStream) {
    private class Glyph(val rank: String, data: FloatArray) {
        val norm: FloatArray
        init {
            val mean = data.average().toFloat()
            val sd = sqrt(data.sumOf { (it-mean).toDouble().pow(2) }).toFloat().coerceAtLeast(.001f)
            norm = FloatArray(data.size) { (data[it]-mean)/sd }
        }
    }
    private val glyphs = DataInputStream(input).use { f ->
        List(f.readInt()) { Glyph(f.readUTF(), FloatArray(19*18) { f.readFloat() }) }
    }

    fun bottom(strip: IntArray): List<String> {
        fun bright(x: Int, y: Int): Boolean {
            val c = strip[y*1024+x]
            return minOf(c shr 16 and 255, c shr 8 and 255, c and 255) > 175
        }
        val normal = (7..38).sumOf { y -> (281..338).count { x -> bright(x,y) } } > 798
        val results = mutableListOf<String>()
        for (cx in if (normal) listOf(290,309,328) else listOf(490,509,528)) {
            val scores = mutableMapOf<String, Float>()
            val patch = FloatArray(342)
            for (y in 4..11) for (x in cx-13..cx-5) {
                var sum = 0f
                var squares = 0f
                for (i in patch.indices) {
                    val value = (245-(strip[(y+i/18)*1024+x+i%18] shr 8 and 255)).coerceIn(0,220).toFloat()
                    patch[i] = value
                    sum += value
                    squares += value*value
                }
                val sd = sqrt(max(1f,squares-sum*sum/342))
                for (g in glyphs) {
                    var dot = 0f
                    for (i in patch.indices) dot += patch[i]*g.norm[i]
                    scores[g.rank] = max(scores[g.rank] ?: -1f, dot/sd)
                }
            }
            val top = scores.entries.sortedByDescending { it.value }
            if (top[0].value < .74f || top[0].value - top[1].value < .05f) return emptyList()
            var rank = top[0].key
            if (rank == "joker") {
                var red = 0
                for (y in 7..38) for (x in cx-9..cx+8) {
                    val c = strip[y*1024+x]
                    if ((c shr 16 and 255) - (c and 255) > 55 && (c shr 8 and 255) < 180) red++
                }
                rank = if (red > 10) "BJ" else "SJ"
            }
            results.add(rank)
        }
        return results
    }

    // 入口文字模板，与 PC 版共用。底色必须是橙色，避免点击下方玩法大厅。
    private val label = Glyph("ddz", "000000000000000000000000000000001fe1f908412401800300660641bf1ff80300660041fd01800303ff18412501801fe07004412501800301fe0041250ff00301821ff12501800300fe00c1a401800300820043a081803ff0c600403f9ff800000000000000000000000000000000".map { it.digitToInt(16) }
        .flatMap { n -> (3 downTo 0).map { ((n shr it) and 1).toFloat() } }.toFloatArray()).norm
    fun rightEntry(pixels: IntArray): Pair<Float,Float>? {
        var best = .55
        var point: Pair<Float,Float>? = null
        val stride = 1024
        for (y in 258..308) for (x in 553..775) {
            val mid = (y+7)*stride+x+32
            var gold = 0
            for (dy in -11..11 step 3) for (dx in -33..33 step 3) {
                val c = pixels[mid+dy*stride+dx]
                val r = c shr 16 and 255
                val g = c shr 8 and 255
                val b = c and 255
                if (r >= 115 && r > g && g > b && r-b > r*.31f) gold++
            }
            if (gold < 74) continue
            var sum = 0.0
            var ss = 0.0
            var dot = 0.0
            for (i in label.indices) {
                val v = pixels[(y+i/64)*stride+x+i%64] and 255
                sum += v
                ss += v*v
                dot += v*label[i]
            }
            val score = dot / sqrt(max(1.0,ss-sum*sum/label.size))
            if (score > best) {
                best = score
                point = (x+32)/1024f to (y+7)/460f
            }
        }
        return point
    }

    companion object {
        fun light(c: Int) = minOf(c shr 16 and 255,c shr 8 and 255,c and 255)
        fun handBand(pixels: IntArray) = pixels.count { light(it)>170 } > pixels.size*.40
        fun lead(face: Float, left: Float, right: Float, text: Float) =
            face >= .08f && min(left,right) >= .4f && text >= .055f

        fun whitePage(p: IntArray) = p.indices.step(7).count { light(p[it]) > 235 } * 7 >= p.size * .72

        // 仅定位二维码三个角上的 1:1:3:1:1 定位图案，不解码内容。
        fun hasQr(p: IntArray,w: Int,h: Int): Boolean {
            fun dark(i: Int) = (p[i] shr 8 and 255) < 115
            val centers = mutableListOf<Pair<Int,Int>>()
            val runs = IntArray(5)
            for (y in 2 until h-2 step 2) {
                runs.fill(0)
                var prev = false
                for (x in 0 until w) {
                    val black = dark(y*w+x)
                    if (black != prev) {
                        if (!black && runs[0] > 0) {
                            val unit = runs.sum()/7f
                            val cx = x-runs[4]-runs[3]-runs[2]/2
                            if (unit >= 1.5 && (0..4).all { abs(runs[it] - (if (it==2) 3 else 1)*unit) <= .75*unit } &&
                                y > unit*4 && h-y > unit*4 &&
                                listOf(-1,1).all { dir ->
                                    dark((y+dir*unit.roundToInt()/2)*w+cx) &&
                                    !dark((y+dir*(2*unit).roundToInt())*w+cx) &&
                                    dark((y+dir*(3*unit).roundToInt())*w+cx)
                                } && centers.none { abs(it.first-cx)<unit*3 && abs(it.second-y)<unit*3 }) {
                                centers.add(cx to y)
                                if (centers.size > 64) return false
                            }
                        }
                        for (i in 0..3) runs[i]=runs[i+1]
                        runs[4]=0
                        prev=black
                    }
                    runs[4]++
                }
            }
            return centers.any { (x,y) -> centers.any { (a,b) ->
                val side = a-x
                side > h*.075 && abs(b-y)<side*.13 && centers.any { (u,v) ->
                    abs(u-x)<side*.13 && abs(v-y-side)<side*.20
                }
            } }
        }

        fun popup(p: IntArray): Pair<Float,Float>? {
            fun white(i: Int): Boolean {
                val c=p[i]
                val v=maxOf(c shr 16 and 255,c shr 8 and 255,c and 255)
                return v>=185 && light(c) >= v*.725
            }
            var best=.78
            var result: Pair<Float,Float>? = null
            for (y in 18..190) for (x in 600..985) {
                val mid=y*1024+x
                if (!white(mid)) continue
                for (r in listOf(5,6,8,10,12)) {
                    var score=0
                    for (i in 2..r) for (s in listOf(-i,i)) {
                        if (white(mid+s*1025)) score++
                        if (white(mid+s*1023)) score++
                        if (!white(mid+s*1024)) score++
                        if (!white(mid+s)) score++
                    }
                    val confidence=score/(8.0*(r-1))
                    if (confidence>best) {
                        best=confidence
                        result=x/1024f to y/460f
                    }
                }
            }
            return result
        }
    }
}
