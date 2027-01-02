package com.ddz.helper

import android.content.Context
import android.graphics.Bitmap
import android.util.Log
import org.json.JSONObject
import java.io.File
import java.io.OutputStream
import java.text.SimpleDateFormat
import java.util.*
import java.util.zip.ZipEntry
import java.util.zip.ZipOutputStream

internal class GameJournal(private val context: Context) {
    private val dir = File(context.noBackupFilesDir,"logs")
    private val fmt = SimpleDateFormat("yyyy-MM-dd HH:mm:ss.SSS",Locale.US)
    private var after: String? = null
    private var lastClick: Map<String,Any?>? = null
    val turns = mutableListOf<Map<String,Any?>>()
    var finalMove: Map<String,Any?>? = null
    var bidScore: Float? = null
    var myBombs = 0
    var endgame = false

    fun log(file: String, data: Map<String,Any?>) {
        try {
            dir.mkdirs()
            val target = File(dir,"$file.jsonl")
            val obj = JSONObject(data).put("timestamp",fmt.format(Date())).put("version","v65.32")
            synchronized(GameJournal::class.java) {
                if (target.length() > 6_000_000) target.renameTo(File(dir,"$file.old.jsonl"))
                target.appendText(obj.toString()+"\n")
            }
        } catch (e: Exception) { Log.w("DDZ","日志写入失败",e) }
    }

    fun click(id: String, pos: Pair<Float,Float>, tap: AutoTapAccessibilityService.Tap?, elapsed: Long) {
        val record = mapOf("event" to "tap","action" to id,"target" to pos.toList(),
            "pixel" to tap?.let { listOf(it.x,it.y) }, "ok" to (tap?.ok == true),
            "status" to (tap?.status ?: "unavailable"),"elapsed_ms" to elapsed,"time" to fmt.format(Date()))
        lastClick = record
        log("navigation",record)
    }

    private fun image(id: String, bmp: Bitmap, vision: ScreenVision, folder: String) {
        var path: String? = null
        try {
            if (AutoTapAccessibilityService.instance?.foreground == "com.tencent.tmgp.sgame") {
                val px=vision.normalized(bmp)
                if (!FrameSignals.whitePage(px) && !FrameSignals.hasQr(px,1024,460)) {
                    val sub=File(dir,folder)
                    sub.mkdirs()
                    val target=File(sub,"$id.jpg")
                    target.outputStream().use { check(bmp.compress(Bitmap.CompressFormat.JPEG,92,it)) }
                    path="$folder/${target.name}"
                    sub.listFiles()?.filter { it.extension=="jpg" }?.sortedByDescending { it.name }
                        ?.drop(60)?.forEach { it.delete() }
                }
            }
        } catch (e:Exception) { Log.w("DDZ","现场截图失败",e) }
        log(if (folder=="stalls") "navigation" else "hard_cases",mapOf("event" to "incident",
            "id" to id,"image" to path,"last_click" to lastClick))
    }

    fun incident(reason: String, bmp: Bitmap, vision: ScreenVision) {
        val id="${System.currentTimeMillis()}_$reason"
        after=id
        image("${id}_before",bmp,vision,"stalls")
    }
    fun followUp(bmp: Bitmap,vision: ScreenVision) {
        val id=after ?: return
        after=null
        image("${id}_after",bmp,vision,"stalls")
    }
    fun hard(reason: String,bmp: Bitmap,vision: ScreenVision) =
        image("${System.currentTimeMillis()}_$reason",bmp,vision,"hard_cases")

    fun finish(role: String?, result: String?, reason: String, tracker: GameStateTracker, mode: String) {
        val game = mapOf("role" to (role ?: "unknown"),"result" to (result ?: JSONObject.NULL),
            "reason" to reason,"bid_score" to bidScore,"mode" to mode,"pending_final" to finalMove,
            "turns" to turns,"actions" to tracker.actionSeq32,"bombs" to tracker.bombNum,
            "my_bombs" to myBombs,"endgame" to endgame)
        if (result == null) log("unsettled_games",game)
        else {
            if (finalMove != null) log("pending_final",mapOf("role" to role,"result" to result,
                "pending_final" to finalMove,"confirmed" to false))
            val peak = turns.maxOfOrNull { (it["wp"] as? Number)?.toDouble() ?: 0.0 } ?: 0.0
            if (result=="lose" && (myBombs>0 || peak>=.72)) log("upset_losses",game+("max_wp" to peak))
            log("games",game)
        }
    }
    fun reset() {
        turns.clear()
        finalMove=null
        myBombs=0
        bidScore=null
        endgame=false
    }

    companion object {
        fun export(context: Context, out: OutputStream) {
            val dir = File(context.noBackupFilesDir,"logs")
            ZipOutputStream(out.buffered()).use { zip ->
                fun add(file: File, name: String) {
                    if (!file.isFile) return
                    zip.putNextEntry(ZipEntry(name))
                    file.inputStream().use { it.copyTo(zip) }
                    zip.closeEntry()
                }
                add(File(context.filesDir,"match_stats.csv"),"match_stats.csv")
                dir.walkTopDown().filter { it.extension in listOf("jpg","jsonl") }.forEach {
                    add(it,it.relativeTo(dir).invariantSeparatorsPath)
                }
            }
        }
    }
}
