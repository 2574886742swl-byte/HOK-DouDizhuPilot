package com.ddz.helper

import android.content.Context
import java.io.File
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

data class StatsSummary(
    val total: Int,
    val wins: Int,
    val llTotal: Int,
    val llWins: Int,
    val fmTotal: Int,
    val fmWins: Int,
    val streak: Int
) {
    fun formatLine(): String {
        if (total == 0) return "战绩：暂无完整对局记录"
        val allPct = wins * 100f / total
        val llStr = if (llTotal > 0) String.format("地主 %.0f%%(%d/%d)", llWins * 100f / llTotal, llWins, llTotal) else "地主 --"
        val fmStr = if (fmTotal > 0) String.format("农民 %.0f%%(%d/%d)", fmWins * 100f / fmTotal, fmWins, fmTotal) else "农民 --"
        val stStr = if (streak >= 0) "连胜$streak" else "连败${-streak}"
        return String.format("战绩：总 %.1f%%(%d/%d) | %s | %s | %s", allPct, wins, total, llStr, fmStr, stStr)
    }
}

/** 本地战绩持久化（对齐 PC match_stats.csv） */
class MatchStatsStore(context: Context) {
    private val file = File(context.filesDir, "match_stats.csv")
    private val fmt = SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US)

    @Synchronized
    fun record(role: String, result: String) {
        if (result != "win" && result != "lose") return
        val needHeader = !file.exists() || file.length() == 0L
        if (needHeader) file.writeText("timestamp,role,result\n")
        val ts = fmt.format(Date())
        file.appendText("$ts,$role,$result\n")
    }

    @Synchronized
    fun clear() {
        try { if (file.exists()) file.delete() } catch (_: Exception) {}
    }

    @Synchronized
    fun summary(): StatsSummary {
        if (!file.exists()) return StatsSummary(0, 0, 0, 0, 0, 0, 0)
        var total = 0; var wins = 0
        var llTotal = 0; var llWins = 0
        var fmTotal = 0; var fmWins = 0
        var streak = 0
        val lines = try { file.readLines() } catch (_: Exception) { emptyList() }
        for (line in lines) {
            if (line.startsWith("timestamp") || line.isBlank()) continue
            val parts = line.split(",")
            if (parts.size < 3) continue
            val role = parts[1].trim()
            val res = parts[2].trim()
            if (res != "win" && res != "lose") continue
            val isWin = (res == "win")
            total++
            if (isWin) wins++
            if (role == "landlord") {
                llTotal++
                if (isWin) llWins++
            } else if (role in listOf("landlord_up","landlord_down","farmer")) {
                fmTotal++
                if (isWin) fmWins++
            }
            streak = if (isWin) {
                if (streak >= 0) streak + 1 else 1
            } else {
                if (streak <= 0) streak - 1 else -1
            }
        }
        return StatsSummary(total, wins, llTotal, llWins, fmTotal, fmWins, streak)
    }
}
