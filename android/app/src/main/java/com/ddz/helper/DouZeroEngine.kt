package com.ddz.helper

import android.content.Context
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import java.nio.FloatBuffer
import kotlin.math.max
import kotlin.math.min
import kotlin.random.Random

data class Move(
    val type: String,
    val cards: List<String>,
    val mainVal: Int,
    val length: Int = 1
) {
    fun display(): String = if (type == "pass") "不出" else cards.joinToString(" ") {
        when (it) {
            "SJ" -> "小王"
            "BJ" -> "大王"
            else -> it
        }
    }
}

data class MoveRecommendation(
    val move: Move,
    val winProb: Float,
    val rawQ: Float,
    val note: String
)

data class PhaseDecision(
    val action: String,
    val winProb: Float,
    val reason: String,
    val bidScore: Float? = null
)

object CardRules {
    val RANK_ORDER = listOf("3", "4", "5", "6", "7", "8", "9", "10", "J", "Q", "K", "A", "2", "SJ", "BJ")
    val RANK_TO_VAL: Map<String, Int> = RANK_ORDER.withIndex().associate { (i, r) -> r to (i + 3) }
    val VAL_TO_RANK: Map<Int, String> = RANK_TO_VAL.entries.associate { (k, v) -> v to k }
    val RANK_TO_COL: Map<String, Int> = RANK_ORDER.withIndex().associate { (i, r) -> r to i }
    val FULL_DECK: Map<String, Int> = RANK_ORDER.associateWith { if (it == "SJ" || it == "BJ") 1 else 4 }

    fun displayRank(r: String): String = when (r) { "SJ" -> "小王"; "BJ" -> "大王"; else -> r }

    fun classifyMove(cards: List<String>): Move? {
        if (cards.isEmpty()) return Move("pass", emptyList(), 0, 0)
        val vals = cards.mapNotNull { RANK_TO_VAL[it] }.sorted()
        if (vals.size != cards.size) return null
        val cnt = vals.groupingBy { it }.eachCount()
        val n = vals.size
        val sortedCards = vals.map { VAL_TO_RANK[it]!! }

        if (n == 2 && vals == listOf(16, 17)) return Move("rocket", sortedCards, 99, 1)
        if (n == 1) return Move("single", sortedCards, vals[0], 1)
        if (n == 2 && cnt.size == 1) return Move("pair", sortedCards, vals[0], 1)
        if (n == 3 && cnt.size == 1) return Move("triple", sortedCards, vals[0], 1)
        if (n == 4 && cnt.size == 1) return Move("bomb", sortedCards, vals[0], 1)
        if (n == 4 && cnt.values.sorted() == listOf(1, 3)) {
            val tv = cnt.entries.first { it.value == 3 }.key
            return Move("triple_1", sortedCards, tv, 1)
        }
        if (n == 5 && cnt.values.sorted() == listOf(2, 3)) {
            val tv = cnt.entries.first { it.value == 3 }.key
            return Move("triple_2", sortedCards, tv, 1)
        }
        if (n == 6 && cnt.values.contains(4)) {
            val qv = cnt.entries.first { it.value == 4 }.key
            return Move("quad_2", sortedCards, qv, 1)
        }
        if (n == 8 && cnt.values.sorted() == listOf(2, 2, 4)) {
            val qv = cnt.entries.first { it.value == 4 }.key
            return Move("quad_2pair", sortedCards, qv, 1)
        }
        val maxSeq = 14
        if (n >= 5 && cnt.size == n && vals.last() <= maxSeq && vals.last() - vals.first() == n - 1) {
            return Move("straight", sortedCards, vals.first(), n)
        }
        if (n >= 6 && n % 2 == 0 && cnt.values.all { it == 2 }) {
            val uniq = cnt.keys.sorted()
            if (uniq.last() <= maxSeq && uniq.last() - uniq.first() == uniq.size - 1) {
                return Move("pair_chain", sortedCards, uniq.first(), uniq.size)
            }
        }
        val triples = cnt.filter { it.value >= 3 && it.key <= maxSeq }.keys.sorted()
        if (triples.size >= 2) {
            for (segLen in triples.size downTo 2) {
                for (i in 0..(triples.size - segLen)) {
                    val seg = triples.subList(i, i + segLen)
                    if (seg.last() - seg.first() == segLen - 1) {
                        val rem = n - segLen * 3
                        if (rem == 0) return Move("plane", sortedCards, seg.first(), segLen)
                        if (rem == segLen) return Move("plane_1", sortedCards, seg.first(), segLen)
                        if (rem == segLen * 2) {
                            val remCnt = cnt.toMutableMap()
                            seg.forEach { remCnt[it] = (remCnt[it] ?: 0) - 3 }
                            if (remCnt.values.all { it % 2 == 0 }) return Move("plane_2", sortedCards, seg.first(), segLen)
                        }
                    }
                }
            }
        }
        return null
    }

    fun removeCards(hand: List<String>, played: List<String>): List<String> {
        val rem = played.groupingBy { it }.eachCount().toMutableMap()
        val out = mutableListOf<String>()
        for (c in hand) {
            val n = rem[c] ?: 0
            if (n > 0) rem[c] = n - 1 else out.add(c)
        }
        return out
    }

    /** 结合外面剩余牌，严格判断某手牌是否全场绝对最大（无人能管） */
    fun isUnbeatable(mv: Move, outside: Map<String, Int>): Boolean {
        if (mv.type == "pass") return false
        if (mv.type == "rocket") return true
        val hasRocket = (outside["SJ"] ?: 0) >= 1 && (outside["BJ"] ?: 0) >= 1
        if (hasRocket) return false
        val maxOutBomb = RANK_ORDER.take(13).filter { (outside[it] ?: 0) >= 4 }.maxOfOrNull { RANK_TO_VAL[it] ?: 0 } ?: 0
        if (mv.type == "bomb") return maxOutBomb < mv.mainVal
        if (maxOutBomb > 0) return false
        return when (mv.type) {
            "single" -> outside.entries.none { (r, c) -> c >= 1 && (RANK_TO_VAL[r] ?: 0) > mv.mainVal }
            "pair" -> outside.entries.none { (r, c) -> c >= 2 && (RANK_TO_VAL[r] ?: 0) > mv.mainVal }
            "triple", "triple_1", "triple_2" -> outside.entries.none { (r, c) -> c >= 3 && (RANK_TO_VAL[r] ?: 0) > mv.mainVal }
            "straight" -> {
                val len = mv.length
                var beatable = false
                for (st in (mv.mainVal + 1)..(15 - len)) {
                    if ((0 until len).all { k -> (outside[VAL_TO_RANK[st + k]] ?: 0) >= 1 }) { beatable = true; break }
                }
                !beatable
            }
            "pair_chain" -> {
                val len = mv.length
                var beatable = false
                for (st in (mv.mainVal + 1)..(15 - len)) {
                    if ((0 until len).all { k -> (outside[VAL_TO_RANK[st + k]] ?: 0) >= 2 }) { beatable = true; break }
                }
                !beatable
            }
            else -> false
        }
    }

    fun canBeat(cand: Move, rival: Move?): Boolean {
        if (rival == null || rival.type == "pass") return cand.type != "pass"
        if (cand.type == "pass") return true
        if (rival.type == "rocket") return false
        if (cand.type == "rocket") return true
        if (cand.type == "bomb") return rival.type != "bomb" || cand.mainVal > rival.mainVal
        return cand.type == rival.type && cand.length == rival.length && cand.mainVal > rival.mainVal
    }

    fun generateLegalMoves(hand: List<String>, rival: Move?): List<Move> {
        val vals = hand.mapNotNull { RANK_TO_VAL[it] }
        val cnt = vals.groupingBy { it }.eachCount()
        val uniq = cnt.keys.sorted()
        val maxSeq = 14
        val res = LinkedHashMap<Pair<String, List<String>>, Move>()

        fun add(type: String, vList: List<Int>, mainV: Int, len: Int = 1) {
            val cards = vList.sorted().map { VAL_TO_RANK[it]!! }
            val m = Move(type, cards, mainV, len)
            if (canBeat(m, rival)) res[type to cards] = m
        }

        if (rival != null && rival.type != "pass") {
            res["pass" to emptyList()] = Move("pass", emptyList(), 0, 0)
        }
        if ((cnt[16] ?: 0) >= 1 && (cnt[17] ?: 0) >= 1) add("rocket", listOf(16, 17), 99)
        for (v in uniq) if (cnt[v] == 4) add("bomb", listOf(v, v, v, v), v)

        val target = if (rival == null || rival.type == "pass") null else rival.type

        if (target == null || target == "single") {
            for (v in uniq) add("single", listOf(v), v)
        }
        if (target == null || target == "pair") {
            for (v in uniq) if ((cnt[v] ?: 0) >= 2) add("pair", listOf(v, v), v)
        }
        if (target in listOf(null, "triple", "triple_1", "triple_2")) {
            val tris = uniq.filter { (cnt[it] ?: 0) >= 3 }
            for (tv in tris) {
                if (target == null || target == "triple") add("triple", listOf(tv, tv, tv), tv)
                if (target == null || target == "triple_1") {
                    for (kv in uniq) if (kv != tv) add("triple_1", listOf(tv, tv, tv, kv), tv)
                }
                if (target == null || target == "triple_2") {
                    for (kv in uniq) if (kv != tv && (cnt[kv] ?: 0) >= 2) add("triple_2", listOf(tv, tv, tv, kv, kv), tv)
                }
            }
        }
        if (target == null || target == "straight") {
            val seq = uniq.filter { it <= maxSeq }
            val reqLen = if (target == "straight") rival?.length else null
            for (i in seq.indices) {
                val run = mutableListOf(seq[i])
                for (j in i + 1 until seq.size) {
                    if (seq[j] == run.last() + 1) {
                        run.add(seq[j])
                        if (run.size >= 5 && (reqLen == null || run.size == reqLen)) {
                            add("straight", run.toList(), run.first(), run.size)
                        }
                    } else break
                }
            }
        }
        if (target == null || target == "pair_chain") {
            val pSeq = uniq.filter { (cnt[it] ?: 0) >= 2 && it <= maxSeq }
            val reqLen = if (target == "pair_chain") rival?.length else null
            for (i in pSeq.indices) {
                val run = mutableListOf(pSeq[i])
                for (j in i + 1 until pSeq.size) {
                    if (pSeq[j] == run.last() + 1) {
                        run.add(pSeq[j])
                        if (run.size >= 3 && (reqLen == null || run.size == reqLen)) {
                            add("pair_chain", run.flatMap { listOf(it, it) }, run.first(), run.size)
                        }
                    } else break
                }
            }
        }
        if (target in listOf(null, "plane", "plane_1", "plane_2")) {
            val tSeq = uniq.filter { (cnt[it] ?: 0) >= 3 && it <= maxSeq }
            val reqLen = if (target != null) rival?.length else null
            for (i in tSeq.indices) {
                val run = mutableListOf(tSeq[i])
                for (j in i + 1 until tSeq.size) {
                    if (tSeq[j] == run.last() + 1) {
                        run.add(tSeq[j])
                        val k = run.size
                        if (k >= 2 && (reqLen == null || k == reqLen)) {
                            val base = run.flatMap { listOf(it, it, it) }
                            if (target == null || target == "plane") add("plane", base, run.first(), k)
                            if (target == null || target == "plane_1") {
                                val pool = uniq.filter { it !in run }.flatMap { v -> List(cnt[v] ?: 0) { v } }.take(10)
                                combinations(pool, k).forEach { w -> add("plane_1", base + w, run.first(), k) }
                            }
                            if (target == null || target == "plane_2") {
                                val pPool = uniq.filter { it !in run && (cnt[it] ?: 0) >= 2 }.take(8)
                                combinations(pPool, k).forEach { w -> add("plane_2", base + w.flatMap { listOf(it, it) }, run.first(), k) }
                            }
                        }
                    } else break
                }
            }
        }
        if (target in listOf(null, "quad_2", "quad_2pair")) {
            val quads = uniq.filter { cnt[it] == 4 }
            for (qv in quads) {
                if (target == null || target == "quad_2") {
                    val pool = uniq.filter { it != qv }.flatMap { v -> List(cnt[v] ?: 0) { v } }.take(10)
                    combinations(pool, 2).forEach { w -> add("quad_2", listOf(qv, qv, qv, qv) + w, qv) }
                }
                if (target == null || target == "quad_2pair") {
                    val pPool = uniq.filter { it != qv && (cnt[it] ?: 0) >= 2 }.take(8)
                    combinations(pPool, 2).forEach { w -> add("quad_2pair", listOf(qv, qv, qv, qv, w[0], w[0], w[1], w[1]), qv) }
                }
            }
        }
        return res.values.toList()
    }

    private fun combinations(list: List<Int>, k: Int): List<List<Int>> {
        val out = mutableListOf<List<Int>>()
        fun dfs(start: Int, cur: MutableList<Int>) {
            if (cur.size == k) { out.add(cur.toList()); return }
            for (i in start until list.size) {
                if (i > start && list[i] == list[i - 1]) continue
                cur.add(list[i]); dfs(i + 1, cur); cur.removeAt(cur.lastIndex)
            }
        }
        dfs(0, mutableListOf())
        return out
    }
}

class GameStateTracker {
    val myPlayedAll = mutableListOf<String>()
    val leftPlayedAll = mutableListOf<String>()
    val rightPlayedAll = mutableListOf<String>()
    val actionSeq32 = mutableListOf<List<String>>()
    private val playedCounts = mutableMapOf<String, Int>()
    private val roundHistory = mutableListOf<Triple<List<String>, List<String>, List<String>>>()
    private var lastLeft: List<String> = emptyList()
    private var lastRight: List<String> = emptyList()
    private var lastMyPlay: List<String> = emptyList()
    private var prevHand: List<String> = emptyList()
    var bottomCardsLocked: List<String> = emptyList()
        private set
    fun lastHandSize(): Int = prevHand.size
    var bidHand = emptyList<String>()
    var expected: List<String>? = null
    var pending: List<String>? = null
    private var recoveredRight = emptyList<String>()
    private var recoveredLeft = emptyList<String>()
    private var boundaryLeft = false
    private var boundaryRight = false
    fun resolveBottom(role: String, hand: List<String>, visible: List<String>): List<String> {
        val delta = if (role == "landlord" && roundHistory.isEmpty()) GameChecks.bottom(bidHand,hand) else emptyList()
        if (delta.size == 3) bottomCardsLocked = delta
        if (bottomCardsLocked.isEmpty() && visible.size == 3 && GameChecks.validCards(visible) &&
            (role != "landlord" || hand.size != 20 || CardRules.removeCards(visible,hand).isEmpty()))
            bottomCardsLocked = visible.toList()
        return bottomCardsLocked
    }
    /** 返回地主目前手里仍未打出的明底牌（结合地主已出记录与顶部记牌器双向扣减） */
    fun remainingLandlordBottom(role: String, outside: Map<String, Int>): List<String> {
        if (role == "landlord" || bottomCardsLocked.isEmpty()) return emptyList()
        val llPlayed = if (role == "landlord_down") leftPlayedAll else rightPlayedAll
        val rem = CardRules.removeCards(bottomCardsLocked, llPlayed)
        val avail = outside.toMutableMap()
        val out = mutableListOf<String>()
        for (c in rem) {
            val n = avail[c] ?: 0
            if (n > 0) { out.add(c); avail[c] = n - 1 }
        }
        return out
    }
    var bombNum: Int = 0
    private var lastOutsideSnap: Map<String, Int>? = null
    private var lastOppCounts: Pair<Int, Int>? = null
    private var lastPlayedLens: Pair<Int, Int> = 0 to 0
        private set
    private val maxPassedSingle = IntArray(3)
    private val maxPassedPair = IntArray(3)
    private val maxPassedBomb = IntArray(3)

    private val maxPassedTriple = IntArray(3)
    private val noLow = IntArray(3)
    private val high = Array(3) { mutableSetOf<Int>() }
    private val bids = IntArray(2)
    fun updateBids(left: Int, right: Int) {
        for ((i,v) in listOf(left,right).withIndex())
            if (v > 0 || bids[i] == 0) bids[i] = if (bids[i] == 0) v else max(bids[i], v)
    }

    fun getPassConstraints(role: String): PassConstraints {
        val my = SearchEnhancer.roleToIdx(role)
        val strengths = IntArray(3)
        strengths[(my+2)%3] = bids[0]
        strengths[(my+1)%3] = bids[1]
        return PassConstraints(maxPassedSingle.copyOf(), maxPassedPair.copyOf(), maxPassedBomb.copyOf(),
            maxPassedTriple.copyOf(), noLow.copyOf(), Array(3) { high[it].toSet() }, strengths)
    }

    private fun recordPassAgainst(passerIdx: Int, moverIdx: Int, cards: List<String>) {
        // 仅记录敌对阵营之间的过牌（地主 <-> 农民），绝不把农民让牌给队友当成“管不起”
        val isOpponent = (passerIdx == 0) != (moverIdx == 0)
        if (!isOpponent || cards.isEmpty()) return
        val mv = CardRules.classifyMove(cards) ?: return
        when (mv.type) {
            "single" -> if (mv.mainVal >= 14 && mv.mainVal > maxPassedSingle[passerIdx]) maxPassedSingle[passerIdx] = mv.mainVal
            "triple", "triple_1", "triple_2" -> if (mv.mainVal >= 11) maxPassedTriple[passerIdx] = max(maxPassedTriple[passerIdx], mv.mainVal)
            "pair" -> if (mv.mainVal >= 11 && mv.mainVal > maxPassedPair[passerIdx]) maxPassedPair[passerIdx] = mv.mainVal
            "bomb" -> if (mv.mainVal > maxPassedBomb[passerIdx]) maxPassedBomb[passerIdx] = mv.mainVal
        }
    }

    fun reset() {
        bidHand = emptyList()
        expected = null
        pending = null
        recoveredLeft = emptyList()
        recoveredRight = emptyList()
        boundaryLeft = false
        boundaryRight = false
        myPlayedAll.clear()
        leftPlayedAll.clear()
        rightPlayedAll.clear()
        actionSeq32.clear()
        playedCounts.clear()
        roundHistory.clear()
        lastLeft = emptyList()
        lastRight = emptyList()
        lastMyPlay = emptyList()
        prevHand = emptyList()
        bottomCardsLocked = emptyList()
        bombNum = 0
        lastOutsideSnap = null
        lastOppCounts = null
        lastPlayedLens = 0 to 0
        maxPassedTriple.fill(0)
        noLow.fill(0)
        high.forEach { it.clear() }
        bids.fill(0)
        maxPassedSingle.fill(0)
        maxPassedPair.fill(0)
        maxPassedBomb.fill(0)
    }

    private fun count(cards: List<String>, step: Int) {
        cards.forEach { playedCounts[it] = (playedCounts[it] ?: 0) + step }
        if (CardRules.classifyMove(cards)?.type in listOf("bomb","rocket")) bombNum += step
    }

    // 识别阶段只预览本轮。交替出相同牌点仍算两手，空闲帧上的残影只记一次。
    fun observe(myHand: List<String>, leftPlayed: List<String>, rightPlayed: List<String>, newTurn: Boolean = true) {
        if (myHand.isNotEmpty()) prevHand = myHand.toList()
        fun seat(raw: List<String>, left: Boolean) {
            if (raw.isNotEmpty() && !GameChecks.playable(raw)) return
            val now = raw.sortedBy { CardRules.RANK_TO_VAL[it] }
            val prev = if (left) lastLeft else lastRight
            val boundary = if (left) boundaryLeft else boundaryRight
            if (boundary && !newTurn && now == prev) return
            if (left) boundaryLeft = false else boundaryRight = false
            val all = if (left) leftPlayedAll else rightPlayedAll
            if (!boundary && prev.isNotEmpty() && now.isNotEmpty()) {
                if (GameChecks.same(now, prev)) return
                if (now.size < prev.size && CardRules.removeCards(now,prev).isEmpty()) return
                if (now.size > prev.size && CardRules.removeCards(prev,now).isEmpty()) {
                    repeat(prev.size) { all.removeAt(all.lastIndex) }
                    count(prev,-1)
                }
            }
            if (now.isNotEmpty()) {
                all.addAll(now)
                count(now,1)
            }
            if (left) lastLeft = now else lastRight = now
        }
        seat(leftPlayed,true)
        seat(rightPlayed,false)
    }

    fun roundActions(right: List<String>, left: List<String>): Pair<List<String>,List<String>> =
        recoveredRight.ifEmpty { right.takeIf { GameChecks.playable(it) }.orEmpty() } to
        recoveredLeft.ifEmpty { left.takeIf { GameChecks.playable(it) }.orEmpty() }

    fun resnetActions(right: List<String>, left: List<String>, role: String): List<List<String>> {
        val (r,l) = roundActions(right,left)
        val tail = when {
            roundHistory.isNotEmpty() -> listOf(r,l)
            r.isEmpty() && l.isEmpty() -> emptyList()
            r.isEmpty() && role != "landlord_up" -> listOf(l)
            else -> listOf(r,l)
        }
        return (actionSeq32 + tail).takeLast(32)
    }

    fun recordMyPlay(cards: List<String>, hand: List<String>) {
        lastMyPlay = cards.toList()
        boundaryLeft = true
        boundaryRight = true
        pending = null
        if (hand.isNotEmpty()) expected = CardRules.removeCards(hand,cards)
        actionSeq32.add(lastMyPlay)
        while (actionSeq32.size > 32) actionSeq32.removeAt(0)
        myPlayedAll.addAll(cards)
        count(cards,1)
    }

    /** 用相邻两轮「顶部官方记牌器差值 + 左右残牌数差值」无歧义反推补录漏拍的对手出牌（同步 PC v65.23） */
    fun reconcileCounterDelta(curOutside: Map<String, Int>?, curLeftN: Int, curRightN: Int): Pair<String, List<String>>? {
        if (curOutside == null || curLeftN <= 0 || curRightN <= 0) return null
        var backfilled: Pair<String, List<String>>? = null
        val prevOut = lastOutsideSnap
        val prevOpp = lastOppCounts
        if (prevOut != null && prevOpp != null) {
            val (prevLN, prevRN) = prevOpp
            val (prevLLen, prevRLen) = lastPlayedLens
            val monotonic = CardRules.RANK_ORDER.all { r -> (curOutside[r] ?: 0) <= (prevOut[r] ?: 0) }
            if (monotonic && curLeftN <= prevLN && curRightN <= prevRN) {
                val delta = HashMap<String, Int>()
                for (r in CardRules.RANK_ORDER) {
                    val d = (prevOut[r] ?: 0) - (curOutside[r] ?: 0)
                    if (d > 0) delta[r] = d
                }
                val obsL = if (prevLLen <= leftPlayedAll.size) leftPlayedAll.subList(prevLLen, leftPlayedAll.size) else emptyList()
                val obsR = if (prevRLen <= rightPlayedAll.size) rightPlayedAll.subList(prevRLen, rightPlayedAll.size) else emptyList()
                val obsCnt = HashMap<String, Int>()
                for (c in obsL) obsCnt[c] = (obsCnt[c] ?: 0) + 1
                for (c in obsR) obsCnt[c] = (obsCnt[c] ?: 0) + 1
                val validSub = obsCnt.entries.all { (r, c) -> (delta[r] ?: 0) >= c }
                if (validSub) {
                    for ((r, c) in obsCnt) delta[r] = (delta[r] ?: 0) - c
                    val missing = ArrayList<String>()
                    for (r in CardRules.RANK_ORDER) {
                        val rem = delta[r] ?: 0
                        repeat(rem) { missing.add(r) }
                    }
                    val missLN = (prevLN - curLeftN) - obsL.size
                    val missRN = (prevRN - curRightN) - obsR.size
                    if (GameChecks.playable(missing)) {
                        if (missLN == missing.size && missRN == 0 && obsL.isEmpty()) {
                            leftPlayedAll.addAll(missing)
                            recoveredLeft = missing
                            lastLeft = missing
                            backfilled = "left" to missing
                        } else if (missRN == missing.size && missLN == 0 && obsR.isEmpty()) {
                            rightPlayedAll.addAll(missing)
                            recoveredRight = missing
                            lastRight = missing
                            backfilled = "right" to missing
                        }
                        if (backfilled != null) count(missing,1)
                    }
                }
            }
        }
        lastOutsideSnap = CardRules.RANK_ORDER.associateWith { r -> curOutside[r] ?: 0 }
        lastOppCounts = curLeftN to curRightN
        lastPlayedLens = leftPlayedAll.size to rightPlayedAll.size
        return backfilled
    }

    fun commitRound(curRight: List<String>, curLeft: List<String>, role: String) {
        val (rNow,lNow) = roundActions(curRight,curLeft)
        val confirmed = resnetActions(rNow,lNow,role)
        if (role.isNotEmpty()) {
            val myIdx = SearchEnhancer.roleToIdx(role)
            val rightIdx = (myIdx + 1) % 3
            val leftIdx = (myIdx + 2) % 3
            for ((p,cards) in listOf(rightIdx to rNow, leftIdx to lNow)) {
                val m = CardRules.classifyMove(cards) ?: continue
                if (m.type == "single" && m.mainVal in 14..15) high[p].add(m.mainVal - 3)
                if (m.type in listOf("triple_1","plane_1")) {
                    val smallest = cards.groupingBy { it }.eachCount().filterValues { it == 1 }.keys
                        .minOfOrNull { CardRules.RANK_TO_VAL.getValue(it) } ?: 0
                    if (smallest >= 10) noLow[p] = max(noLow[p], min(11,smallest))
                }
            }
            if (lastMyPlay.isNotEmpty() && rNow.isEmpty()) recordPassAgainst(rightIdx, myIdx, lastMyPlay)
            if (rNow.isNotEmpty() && lNow.isEmpty()) recordPassAgainst(leftIdx, rightIdx, rNow)
            else if (rNow.isEmpty() && lastMyPlay.isNotEmpty() && lNow.isEmpty()) recordPassAgainst(leftIdx, myIdx, lastMyPlay)
        }
        roundHistory.add(Triple(lastMyPlay, rNow, lNow))
        if (roundHistory.size > 20) roundHistory.removeAt(0)
        actionSeq32.clear()
        actionSeq32.addAll(confirmed)
        recoveredRight = emptyList()
        recoveredLeft = emptyList()
    }

    fun buildAligned15(curRight: List<String>, curLeft: List<String>): List<List<String>> {
        val (rNow,lNow) = roundActions(curRight,curLeft)
        val flat = mutableListOf<List<String>>()
        for ((myM, rM, lM) in roundHistory.takeLast(4)) {
            flat.add(myM); flat.add(rM); flat.add(lM)
        }
        flat.add(lastMyPlay); flat.add(rNow); flat.add(lNow)
        while (flat.size < 15) flat.add(0, emptyList())
        return flat.takeLast(15)
    }

    fun fallbackOutside(myHand: List<String>): Map<String, Int> {
        val myCnt = myHand.groupingBy { it }.eachCount()
        return CardRules.RANK_ORDER.associateWith { r ->
            max(0, (CardRules.FULL_DECK[r] ?: 0) - (playedCounts[r] ?: 0) - (myCnt[r] ?: 0))
        }
    }

    private fun multisetDiff(before: List<String>, after: List<String>): List<String> {
        val rem = after.groupingBy { it }.eachCount().toMutableMap()
        val out = mutableListOf<String>()
        for (c in before) {
            val n = rem[c] ?: 0
            if (n > 0) rem[c] = n - 1 else out.add(c)
        }
        return out
    }
}

class DouZeroEngine(private val appContext: Context, initMode: String = "wp") {
    private val env: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val resnetSessions = mutableMapOf<String, OrtSession>()
    private val legacySessions = mutableMapOf<String, OrtSession>() // 严格加载自 assets/wp/
    private val adpSessions = mutableMapOf<String, OrtSession>()    // 严格加载自 assets/adp/
    private var bidSlSession: OrtSession? = null
    @Volatile var activeMode: String = initMode // "wp" = 稳赢上星, "adp" = 高倍率冲分
    @Volatile var resnetWeight: Float = 0.90f // 同步 PC v65.18：WP+ResNet 10:90 集成默认权重

    private fun makeOrtOpts(): OrtSession.SessionOptions = OrtSession.SessionOptions().apply {
        setIntraOpNumThreads(2)
        setInterOpNumThreads(1)
    }

    init {
        // 防手机 OOM 重启：按当前模式只加载必需模型（绝不同时把 WP+ResNet+ADP 全部 10 个模型塞进内存）
        ensureModeLoaded(initMode)
        try {
            val bytes = appContext.assets.open("bid_sl.onnx").use { it.readBytes() }
            bidSlSession = env.createSession(bytes, makeOrtOpts())
        } catch (_: Exception) {}
    }

    @Synchronized
    fun ensureModeLoaded(mode: String) {
        activeMode = mode
        if (mode == "adp") {
            // 切到 ADP 时释放 WP/ResNet 释放大块内存
            if (adpSessions.size < 3) {
                resnetSessions.values.forEach { try { it.close() } catch (_: Exception) {} }; resnetSessions.clear()
                legacySessions.values.forEach { try { it.close() } catch (_: Exception) {} }; legacySessions.clear()
                for (role in listOf("landlord", "landlord_up", "landlord_down")) {
                    if (role !in adpSessions) {
                        try {
                            val bytes = appContext.assets.open("adp/$role.onnx").use { it.readBytes() }
                            adpSessions[role] = env.createSession(bytes, makeOrtOpts())
                        } catch (_: Exception) {}
                    }
                }
            }
        } else {
            // 切到 WP 时释放 ADP，仅加载 WP + ResNet
            if (adpSessions.isNotEmpty()) {
                adpSessions.values.forEach { try { it.close() } catch (_: Exception) {} }; adpSessions.clear()
            }
            for (role in listOf("landlord", "landlord_up", "landlord_down")) {
                if (role !in legacySessions) {
                    try {
                        val bytes = appContext.assets.open("wp/$role.onnx").use { it.readBytes() }
                        legacySessions[role] = env.createSession(bytes, makeOrtOpts())
                    } catch (_: Exception) {}
                }
                if (role !in resnetSessions) {
                    try {
                        val bytes = appContext.assets.open("resnet/$role.onnx").use { it.readBytes() }
                        resnetSessions[role] = env.createSession(bytes, makeOrtOpts())
                    } catch (_: Exception) {}
                }
            }
        }
    }

    fun hasResNet(): Boolean = resnetSessions.size == 3
    fun isResNetActive(): Boolean = !isAdpActive() && hasResNet() && resnetWeight > 0.001f
    fun hasWp(): Boolean = legacySessions.size == 3
    fun hasAdp(): Boolean = adpSessions.size == 3
    fun isAdpActive(): Boolean = (activeMode == "adp")
    fun hasBidSl(): Boolean = bidSlSession != null
    fun loadedCount(): Int = if (activeMode == "adp") adpSessions.size else max(legacySessions.size, resnetSessions.size)
    fun engineLabel(): String = if (activeMode == "adp") {
        if (hasAdp()) "ADP" else "ADP缺失"
    } else {
        when {
            hasWp() && isResNetActive() -> "WP+RN"
            hasWp() -> "WP"
            hasResNet() -> "RN"
            else -> "WP缺失"
        }
    }

    /** 1200 局自博弈留出验证标定的 4 组 Platt Scaling 真实胜率映射（严格单调递增，永不倒挂） */
    private fun plattWp(qf: Float, role: String, isOpen: Boolean): Float {
        val (a, b) = when {
            isOpen && role == "landlord" -> 7.676819f to 0.526850f
            isOpen -> 3.847946f to -0.971170f
            role == "landlord" -> 9.738542f to 0.342157f
            else -> 8.933572f to -0.883057f
        }
        val z = (a * qf + b).coerceIn(-30f, 30f).toDouble()
        return (1.0 / (1.0 + kotlin.math.exp(-z))).toFloat().coerceIn(0.01f, 0.995f)
    }

    private fun cardsTo54(cards: List<String>): FloatArray {
        val vec = FloatArray(54)
        val cnt = cards.groupingBy { it }.eachCount()
        for ((r, c) in cnt) {
            val idx = CardRules.RANK_TO_COL[r] ?: continue
            if (idx < 13) for (k in 0 until min(c, 4)) vec[idx * 4 + k] = 1f
            else if (r == "SJ") vec[52] = 1f
            else if (r == "BJ") vec[53] = 1f
        }
        return vec
    }

    private fun countsTo54(counts: Map<String, Int>): FloatArray {
        val vec = FloatArray(54)
        for ((r, c) in counts) {
            if (c <= 0) continue
            val idx = CardRules.RANK_TO_COL[r] ?: continue
            if (idx < 13) for (k in 0 until min(c, 4)) vec[idx * 4 + k] = 1f
            else if (r == "SJ") vec[52] = 1f
            else if (r == "BJ") vec[53] = 1f
        }
        return vec
    }

    private fun numOneHot(n: Int, maxN: Int): FloatArray {
        val vec = FloatArray(maxN)
        vec[n.coerceIn(1, maxN) - 1] = 1f
        return vec
    }

    fun evaluate(
        hand: List<String>,
        rival: Move?,
        role: String,
        outsideCounts: Map<String, Int>,
        aligned15: List<List<String>>,
        curLeft: List<String>,
        curRight: List<String>,
        leftPlayedAll: List<String>,
        rightPlayedAll: List<String>,
        leftN: Int,
        rightN: Int,
        bombNum: Int,
        remLandlordBottom: List<String> = emptyList(),
        myPlayedAll: List<String> = emptyList(),
        bottomCards: List<String> = emptyList(),
        actionSeq32: List<List<String>> = emptyList(),
        enableSearch: Boolean = true,
        passConstraints: PassConstraints? = null,
        isOpen: Boolean = false,
        timing: MutableMap<String,Double>? = null
    ): List<MoveRecommendation> {
        val begin = System.nanoTime()
        var step = begin
        fun mark(label: String) {
            if (timing == null) return
            val now=System.nanoTime()
            timing[label]=(now-step)/1e6
            step=now
        }
        val useAdp = isAdpActive()
        val legSess = if (useAdp) adpSessions[role] else legacySessions[role]
        val wRn = if (!useAdp) resnetWeight.coerceIn(0f, 1f) else 0f
        val resSess = if (!useAdp && (wRn > 0.001f || legSess == null)) resnetSessions[role] else null
        if (resSess == null && legSess == null) return emptyList()
        val legal = CardRules.generateLegalMoves(hand, rival)
        if (legal.isEmpty()) return listOf(MoveRecommendation(Move("pass", emptyList(), 0, 0), 0.5f, 0f, "无合法牌型"))

        val myHandVec = cardsTo54(hand)
        val otherVec = countsTo54(outsideCounts)
        val lastActVec = cardsTo54(if (rival != null && rival.type != "pass") rival.cards else emptyList())
        val bombVec = FloatArray(15).apply { this[bombNum.coerceIn(0, 14)] = 1f }

        val prefix: FloatArray = if (role == "landlord") {
            concat(myHandVec, otherVec, lastActVec, cardsTo54(leftPlayedAll), cardsTo54(rightPlayedAll), numOneHot(leftN, 17), numOneHot(rightN, 17), bombVec)
        } else {
            val isDown = (role == "landlord_down")
            val llPlayed = cardsTo54(if (isDown) leftPlayedAll else rightPlayedAll)
            val tmPlayed = cardsTo54(if (isDown) rightPlayedAll else leftPlayedAll)
            val lastLl = cardsTo54(if (isDown) curLeft else curRight)
            val lastTm = cardsTo54(if (isDown) curRight else curLeft)
            val llN = if (isDown) leftN else rightN
            val tmN = if (isDown) rightN else leftN
            concat(myHandVec, otherVec, llPlayed, tmPlayed, lastActVec, lastLl, lastTm, numOneHot(llN, 20), numOneHot(tmN, 17), bombVec)
        }

        val xDim = prefix.size + 54
        val nAct = legal.size
        val xData = FloatArray(nAct * xDim)
        for (i in legal.indices) {
            System.arraycopy(prefix, 0, xData, i * xDim, prefix.size)
            val actVec = cardsTo54(legal[i].cards)
            System.arraycopy(actVec, 0, xData, i * xDim + prefix.size, 54)
        }

        val zSingle = FloatArray(5 * 162)
        val recent = aligned15.takeLast(15)
        val pad = 15 - recent.size
        for (i in recent.indices) {
            val v = cardsTo54(recent[i])
            System.arraycopy(v, 0, zSingle, (pad + i) * 54, 54)
        }
        val zData = FloatArray(nAct * 5 * 162)
        for (i in 0 until nAct) System.arraycopy(zSingle, 0, zData, i * 5 * 162, 5 * 162)

        val qVals = FloatArray(nAct)
        val qRes = if (resSess != null) FloatArray(nAct) else null
        val qLeg = if (legSess != null) FloatArray(nAct) else null
        val useResNet = (resSess != null && legSess == null)
        val isEnsemble = (resSess != null && legSess != null)
        mark("features")
        if (resSess != null) {
            // DouZero ResNet (env_res._get_obs_resnet): z=[nAct, 40, 54], x=[nAct, 15]
            val llN = when (role) { "landlord" -> hand.size; "landlord_down" -> leftN; else -> rightN }
            val upN = when (role) { "landlord_up" -> hand.size; "landlord" -> leftN; else -> rightN }
            val dnN = when (role) { "landlord_down" -> hand.size; "landlord" -> rightN; else -> leftN }
            val numLeft54 = concat(numOneHot(llN, 20), numOneHot(upN, 17), numOneHot(dnN, 17))
            val btm54 = cardsTo54(bottomCards)
            val llPlayed54 = cardsTo54(when (role) { "landlord" -> myPlayedAll; "landlord_down" -> leftPlayedAll; else -> rightPlayedAll })
            val upPlayed54 = cardsTo54(when (role) { "landlord_up" -> myPlayedAll; "landlord" -> leftPlayedAll; else -> rightPlayedAll })
            val dnPlayed54 = cardsTo54(when (role) { "landlord_down" -> myPlayedAll; "landlord" -> rightPlayedAll; else -> leftPlayedAll })

            val seqTail = actionSeq32.takeLast(32).reversed()
            val pad32 = 32 - seqTail.size
            val static39 = FloatArray(39 * 54)
            System.arraycopy(numLeft54, 0, static39, 0 * 54, 54)
            System.arraycopy(myHandVec, 0, static39, 1 * 54, 54)
            System.arraycopy(otherVec, 0, static39, 2 * 54, 54)
            System.arraycopy(btm54, 0, static39, 3 * 54, 54)
            System.arraycopy(llPlayed54, 0, static39, 4 * 54, 54)
            System.arraycopy(upPlayed54, 0, static39, 5 * 54, 54)
            System.arraycopy(dnPlayed54, 0, static39, 6 * 54, 54)
            for (rIdx in 0 until pad32) {
                val base = (7 + rIdx) * 54
                for (k in 0 until 54) static39[base + k] = -1f
            }
            for (i in seqTail.indices) {
                val v = cardsTo54(seqTail[i])
                System.arraycopy(v, 0, static39, (7 + pad32 + i) * 54, 54)
            }

            val zRes = FloatArray(nAct * 40 * 54)
            val xRes = FloatArray(nAct * 15)
            val xSingle = if (role == "landlord") {
                floatArrayOf(1f, 0.5f, 1f, 1f, 1f, 1f, 1f, 5f, -4f, 1f, 1f, 1f, 1f, 1f, 1f)
            } else {
                floatArrayOf(1f, 0.2f, 1f, 1f, 3.5f, 1f, 1f, 5f, 4f, 1.035f, 1f, 0.15f, 1f, 2.5f, 1.2f)
            }
            for (i in legal.indices) {
                val actVec = cardsTo54(legal[i].cards)
                val zOff = i * 40 * 54
                System.arraycopy(actVec, 0, zRes, zOff, 54)
                System.arraycopy(static39, 0, zRes, zOff + 54, 39 * 54)
                System.arraycopy(xSingle, 0, xRes, i * 15, 15)
            }
            OnnxTensor.createTensor(env, FloatBuffer.wrap(zRes), longArrayOf(nAct.toLong(), 40, 54)).use { zt ->
                OnnxTensor.createTensor(env, FloatBuffer.wrap(xRes), longArrayOf(nAct.toLong(), 15)).use { xt ->
                    resSess!!.run(mapOf("z" to zt, "x" to xt)).use { res ->
                        @Suppress("UNCHECKED_CAST")
                        val raw = res[0].value as Array<FloatArray>
                        for (i in 0 until nAct) qRes!![i] = raw[i][0]
                    }
                }
            }
        }
        mark("resnet")
        if (legSess != null) {
            val zTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(zData), longArrayOf(nAct.toLong(), 5, 162))
            val xTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(xData), longArrayOf(nAct.toLong(), xDim.toLong()))
            zTensor.use { zt ->
                xTensor.use { xt ->
                    legSess.run(mapOf("z" to zt, "x" to xt)).use { res ->
                        @Suppress("UNCHECKED_CAST")
                        val raw = res[0].value as Array<FloatArray>
                        for (i in 0 until nAct) qLeg!![i] = raw[i][0]
                    }
                }
            }
        }
        mark("primary")
        val dispWpVals = FloatArray(nAct)
        if (isEnsemble) {
            // 排序键 qVals 严格保留已验证的 10:90 融合公式；dispWpVals 走严格单调 Platt Scaling 真实胜率
            for (i in 0 until nAct) {
                val wpL = max(0.01f, min(0.995f, (qLeg!![i] + 1f) / 2f))
                val qr = qRes!![i]
                val wpR = max(0.01f, min(0.995f, (kotlin.math.tanh(qr / 1.5f) + 1f) / 2f))
                val wpMix = (1f - wRn) * wpL + wRn * wpR
                val qfMix = 2f * wpMix - 1f
                qVals[i] = qfMix
                dispWpVals[i] = plattWp(qfMix, role, isOpen)
            }
        } else if (qRes != null) {
            System.arraycopy(qRes, 0, qVals, 0, nAct)
            for (i in 0 until nAct) {
                val qr = qRes[i]
                dispWpVals[i] = max(0.01f, min(0.995f, (kotlin.math.tanh(qr / (if (qr >= 0f) 0.25f else 0.12f)) + 1f) / 2f))
            }
        } else if (qLeg != null) {
            System.arraycopy(qLeg, 0, qVals, 0, nAct)
            for (i in 0 until nAct) {
                val ql = qLeg[i]
                dispWpVals[i] = if (useAdp) max(0.01f, min(0.995f, (kotlin.math.tanh(ql / 1.5f) + 1f) / 2f)) else max(0.01f, min(0.995f, (ql + 1f) / 2f))
            }
        }

        val llNNow = if (role == "landlord_down") leftN else if (role == "landlord_up") rightN else 0
        val llFullKnown = (role != "landlord" && llNNow in 1..3 && remLandlordBottom.size == llNNow)
        val oppCheckMap = if (llFullKnown) remLandlordBottom.groupingBy { it }.eachCount() else outsideCounts
        val llLastKnownVal = if (role == "landlord_up" && rightN == 1 && remLandlordBottom.size == 1) {
            CardRules.RANK_TO_VAL[remLandlordBottom[0]]
        } else null
        // 农民队友控权且只剩 1 张牌、外面无人能压住时，直接让牌放队友秒走（避免多此一举先压队友再喂小单）
        val consistent = llFullKnown || (leftN > 0 && rightN > 0 && outsideCounts.values.sum() == leftN + rightN)
        val floor = if (role == "landlord") min(leftN,rightN) else llNNow
        mark("blend")
        val chain = if (enableSearch && consistent) GameChecks.guaranteed(hand,rival,oppCheckMap,floor,useAdp) else null
        mark("chain")
        val tmNNow = if (role == "landlord_down") rightN else if (role == "landlord_up") leftN else 0
        val tmHoldsControl = (role == "landlord_down" && curRight.isNotEmpty() && curLeft.isEmpty()) ||
            (role == "landlord_up" && curLeft.isNotEmpty() && curRight.isEmpty())
        val letTeammateWin = (consistent && role != "landlord" && tmNNow == 1 && tmHoldsControl &&
            rival != null && rival.type != "pass" && CardRules.isUnbeatable(rival, oppCheckMap))

        val scored = legal.mapIndexed { idx, mv ->
            val qf = qVals[idx]
            val isInstantWin = (mv.type != "pass" && mv.cards.size == hand.size)
            val forced = chain != null && mv == chain
            val isTwoStepWin = consistent && !useAdp && !isInstantWin && mv.type != "pass" && hand.size <= 14 &&
                CardRules.isUnbeatable(mv, oppCheckMap) &&
                CardRules.classifyMove(CardRules.removeCards(hand, mv.cards)) != null
            val isCourtesyPass = !useAdp && !isInstantWin && letTeammateWin && mv.type == "pass"
            // 地主上家报单精准顶牌：已知地主最后 1 张明牌时，避免送比它小的单张
            val feedsLandlordLast = !isInstantWin && llLastKnownVal != null && mv.type == "single" && mv.mainVal < llLastKnownVal
            val wp = when {
                isInstantWin -> 1.0f
                forced || isTwoStepWin -> 0.999f
                isCourtesyPass -> 0.999f
                else -> dispWpVals[idx]
            }
            val sortKey = when {
                isInstantWin -> qf + 100f
                forced -> qf + 60f
                isTwoStepWin -> qf + 50f
                isCourtesyPass -> qf + 40f
                feedsLandlordLast -> qf - 2.5f
                else -> qf + if (qf >= 0.95f && mv.type in listOf("triple_1", "triple_2", "plane_1", "plane_2")) 0.012f * mv.cards.size else 0f
            }
            val note = when {
                isInstantWin -> "绝杀必胜"
                forced -> "残局必胜链"
                isTwoStepWin -> if (llFullKnown) "残局明牌必胜" else "残局必胜抢权"
                isCourtesyPass -> "放队友报单必胜"
                feedsLandlordLast -> "避送地主明单"
                else -> String.format(if (useAdp) "ADP=%+.2f" else "Q=%+.3f", qf)
            }
            sortKey to MoveRecommendation(mv, wp, qf, note)
        }
        var ranked = scored.sortedByDescending { it.first }.map { it.second }
        mark("rank")
        if (enableSearch && consistent && ranked.size >= 2 && ranked[0].winProb < 0.998f) {
            // 纯胜率残局 Alpha-Beta 仅在 WP 模式启用；ADP 模式直接走 ADP 自身 3 模型的 2 步前瞻，绝不破坏炸弹翻倍策略
            val exactSolved = if (!useAdp) SearchEnhancer.solveEndgame(
                rankedRecs = ranked, hand = hand, rival = rival, role = role,
                outsideCounts = outsideCounts, curLeft = curLeft, curRight = curRight,
                leftN = leftN, rightN = rightN, remLandlordBottom = remLandlordBottom,
                budgetMs = 900L,
                passConstraints = passConstraints
            ) else null
            if (exactSolved != null) {
                ranked = exactSolved
            } else if (useAdp && adpSessions.size == 3) {
                // 同步 PC v65.17：WP 模式关闭中局 2-ply 前瞻（400 局严格对照胜率持平且提速 7.8×），仅 ADP 保留
                ranked = enhanceWith2PlyLookahead(
                    ranked = ranked, hand = hand, rival = rival, role = role,
                    outsideCounts = outsideCounts, aligned15 = aligned15,
                    curLeft = curLeft, curRight = curRight,
                    leftPlayedAll = leftPlayedAll, rightPlayedAll = rightPlayedAll,
                    leftN = leftN, rightN = rightN, bombNum = bombNum,
                    remLandlordBottom = remLandlordBottom, myPlayedAll = myPlayedAll,
                    budgetMs = 750L, passConstraints = passConstraints
                ) ?: ranked
            }
        }
        mark(if(useAdp) "lookahead" else "pimc")
        return ranked
    }

    private fun intHandToStrings(arr: IntArray): List<String> {
        val out = ArrayList<String>(20)
        for (i in 0 until 15) {
            val r = CardRules.RANK_ORDER[i]
            repeat(arr[i]) { out.add(r) }
        }
        return out
    }

    private fun evalGreedyLegacy(
        role: String,
        hand: List<String>,
        rival: Move?,
        outsideCounts: Map<String, Int>,
        aligned15: List<List<String>>,
        curLeft: List<String>,
        curRight: List<String>,
        leftPlayedAll: List<String>,
        rightPlayedAll: List<String>,
        leftN: Int,
        rightN: Int,
        bombNum: Int
    ): Pair<Move, Float>? {
        val useAdp = isAdpActive()
        val sess = (if (useAdp) adpSessions[role] else legacySessions[role]) ?: return null
        val legal = CardRules.generateLegalMoves(hand, rival)
        if (legal.isEmpty()) return Move("pass", emptyList(), 0, 0) to 0.5f
        for (mv in legal) {
            if (mv.type != "pass" && mv.cards.size == hand.size) return mv to 1.0f
        }
        val myHandVec = cardsTo54(hand)
        val otherVec = countsTo54(outsideCounts)
        val lastActVec = cardsTo54(if (rival != null && rival.type != "pass") rival.cards else emptyList())
        val bombVec = FloatArray(15).apply { this[bombNum.coerceIn(0, 14)] = 1f }
        val prefix: FloatArray = if (role == "landlord") {
            concat(myHandVec, otherVec, lastActVec, cardsTo54(leftPlayedAll), cardsTo54(rightPlayedAll), numOneHot(leftN, 17), numOneHot(rightN, 17), bombVec)
        } else {
            val isDown = (role == "landlord_down")
            val llPlayed = cardsTo54(if (isDown) leftPlayedAll else rightPlayedAll)
            val tmPlayed = cardsTo54(if (isDown) rightPlayedAll else leftPlayedAll)
            val lastLl = cardsTo54(if (isDown) curLeft else curRight)
            val lastTm = cardsTo54(if (isDown) curRight else curLeft)
            val llN = if (isDown) leftN else rightN
            val tmN = if (isDown) rightN else leftN
            concat(myHandVec, otherVec, llPlayed, tmPlayed, lastActVec, lastLl, lastTm, numOneHot(llN, 20), numOneHot(tmN, 17), bombVec)
        }
        val xDim = prefix.size + 54
        val nAct = legal.size
        val xData = FloatArray(nAct * xDim)
        for (i in legal.indices) {
            System.arraycopy(prefix, 0, xData, i * xDim, prefix.size)
            val actVec = cardsTo54(legal[i].cards)
            System.arraycopy(actVec, 0, xData, i * xDim + prefix.size, 54)
        }
        val zSingle = FloatArray(5 * 162)
        val recent = aligned15.takeLast(15)
        val pad = 15 - recent.size
        for (i in recent.indices) {
            val v = cardsTo54(recent[i])
            System.arraycopy(v, 0, zSingle, (pad + i) * 54, 54)
        }
        val zData = FloatArray(nAct * 5 * 162)
        for (i in 0 until nAct) System.arraycopy(zSingle, 0, zData, i * 5 * 162, 5 * 162)

        var bestIdx = 0
        var bestQ = -10f
        OnnxTensor.createTensor(env, FloatBuffer.wrap(zData), longArrayOf(nAct.toLong(), 5, 162)).use { zt ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(xData), longArrayOf(nAct.toLong(), xDim.toLong())).use { xt ->
                sess.run(mapOf("z" to zt, "x" to xt)).use { res ->
                    @Suppress("UNCHECKED_CAST")
                    val raw = res[0].value as Array<FloatArray>
                    for (i in 0 until nAct) {
                        if (raw[i][0] > bestQ) { bestQ = raw[i][0]; bestIdx = i }
                    }
                }
            }
        }
        val wp = if (useAdp) max(0.01f, min(0.995f, (kotlin.math.tanh(bestQ / 1.5f) + 1f) / 2f)) else max(0.01f, min(0.995f, (bestQ + 1f) / 2f))
        return legal[bestIdx] to wp
    }

    /**
     * 中后期 2-Ply 博弈前瞻：仅在手牌 <= 15 且前两名候选胜率接近（<= 8%）时触发，
     * 抽样 2 组对手手牌模拟下两家应手再回看我方局面，超时立即回退原排序。
     */
    private fun enhanceWith2PlyLookahead(
        ranked: List<MoveRecommendation>,
        hand: List<String>,
        rival: Move?,
        role: String,
        outsideCounts: Map<String, Int>,
        aligned15: List<List<String>>,
        curLeft: List<String>,
        curRight: List<String>,
        leftPlayedAll: List<String>,
        rightPlayedAll: List<String>,
        leftN: Int,
        rightN: Int,
        bombNum: Int,
        remLandlordBottom: List<String>,
        myPlayedAll: List<String>,
        budgetMs: Long = 700L,
        passConstraints: PassConstraints? = null
    ): List<MoveRecommendation>? {
        if (hand.size > 15 || ranked.size < 2) return null
        val topWp = ranked[0].winProb
        if (topWp - ranked[1].winProb > 0.08f) return null

        val candCount = ranked.take(3).count { topWp - it.winProb <= 0.08f }.coerceAtLeast(2)
        val myIdx = SearchEnhancer.roleToIdx(role)
        val p1Idx = (myIdx + 1) % 3 // 右家
        val p2Idx = (myIdx + 2) % 3 // 左家
        val p1Role = SearchEnhancer.idxToRole(p1Idx)
        val p2Role = SearchEnhancer.idxToRole(p2Idx)
        val lastPlayerInit = when {
            rival == null || rival.type == "pass" -> myIdx
            curLeft.isNotEmpty() -> p2Idx
            curRight.isNotEmpty() -> p1Idx
            else -> p2Idx
        }

        val deadline = System.nanoTime() + budgetMs * 1_000_000L
        val rng = Random(hand.hashCode().toLong() * 17L + leftN * 7 + rightN)
        val numSamples = 6
        val sumScores = FloatArray(candCount)
        var doneSamples = 0

        for (s in 0 until numSamples) {
            if (System.nanoTime() > deadline) break
            val handsArr = SearchEnhancer.sampleThreeHands(hand, role, outsideCounts, leftN, rightN, remLandlordBottom, rng, passConstraints) ?: return null
            val h1Base = intHandToStrings(handsArr[p1Idx])
            val h2Base = intHandToStrings(handsArr[p2Idx])
            val sampleRes = FloatArray(candCount)
            var ok = true

            for (ci in 0 until candCount) {
                if (System.nanoTime() > deadline) { ok = false; break }
                val cand = ranked[ci].move
                val myNextHand = if (cand.type == "pass") hand else CardRules.removeCards(hand, cand.cards)
                val myPlayedNext = if (cand.type == "pass") myPlayedAll else myPlayedAll + cand.cards
                var curBomb = bombNum + if (cand.type in listOf("bomb", "rocket")) 1 else 0
                var lastP = if (cand.type == "pass") lastPlayerInit else myIdx
                var lastMv: Move? = if (cand.type == "pass") rival else cand

                // 模拟右家 (p1) 应手
                val p1Rival = if (lastP == p1Idx) null else lastMv
                val p1Out = (myNextHand + h2Base).groupingBy { it }.eachCount()
                val p1Aligned = (aligned15.takeLast(14) + listOf(cand.cards))
                val p1Res = evalGreedyLegacy(
                    role = p1Role, hand = h1Base, rival = p1Rival, outsideCounts = p1Out,
                    aligned15 = p1Aligned, curLeft = cand.cards, curRight = curLeft,
                    leftPlayedAll = myPlayedNext, rightPlayedAll = leftPlayedAll,
                    leftN = myNextHand.size, rightN = h2Base.size, bombNum = curBomb
                )
                if (p1Res == null) { ok = false; break }
                val m1 = p1Res.first
                val h1Next = if (m1.type == "pass") h1Base else CardRules.removeCards(h1Base, m1.cards)
                val rPlayedNext = if (m1.type == "pass") rightPlayedAll else rightPlayedAll + m1.cards
                if (m1.type != "pass") {
                    lastP = p1Idx; lastMv = m1
                    if (m1.type in listOf("bomb", "rocket")) curBomb++
                }
                if (h1Next.isEmpty()) {
                    val sameTeam = (myIdx != 0 && p1Idx != 0)
                    sampleRes[ci] = if (sameTeam) 0.99f else 0.01f
                    continue
                }

                // 模拟左家 (p2) 应手
                if (System.nanoTime() > deadline) { ok = false; break }
                val p2Rival = if (lastP == p2Idx) null else lastMv
                val p2Out = (myNextHand + h1Next).groupingBy { it }.eachCount()
                val p2Aligned = (p1Aligned.takeLast(14) + listOf(m1.cards))
                val p2Res = evalGreedyLegacy(
                    role = p2Role, hand = h2Base, rival = p2Rival, outsideCounts = p2Out,
                    aligned15 = p2Aligned, curLeft = m1.cards, curRight = cand.cards,
                    leftPlayedAll = rPlayedNext, rightPlayedAll = myPlayedNext,
                    leftN = h1Next.size, rightN = myNextHand.size, bombNum = curBomb
                )
                if (p2Res == null) { ok = false; break }
                val m2 = p2Res.first
                val h2Next = if (m2.type == "pass") h2Base else CardRules.removeCards(h2Base, m2.cards)
                val lPlayedNext = if (m2.type == "pass") leftPlayedAll else leftPlayedAll + m2.cards
                if (m2.type != "pass") {
                    lastP = p2Idx; lastMv = m2
                    if (m2.type in listOf("bomb", "rocket")) curBomb++
                }
                if (h2Next.isEmpty()) {
                    val sameTeam = (myIdx != 0 && p2Idx != 0)
                    sampleRes[ci] = if (sameTeam) 0.99f else 0.01f
                    continue
                }

                // 回到我方回合，评估下一轮最优胜率
                if (System.nanoTime() > deadline) { ok = false; break }
                val myNextRival = if (lastP == myIdx) null else lastMv
                val myNextOut = (h1Next + h2Next).groupingBy { it }.eachCount()
                val myNextAligned = (p2Aligned.takeLast(14) + listOf(m2.cards))
                val myNextRes = evalGreedyLegacy(
                    role = role, hand = myNextHand, rival = myNextRival, outsideCounts = myNextOut,
                    aligned15 = myNextAligned, curLeft = m2.cards, curRight = m1.cards,
                    leftPlayedAll = lPlayedNext, rightPlayedAll = rPlayedNext,
                    leftN = h2Next.size, rightN = h1Next.size, bombNum = curBomb
                )
                if (myNextRes == null) { ok = false; break }
                sampleRes[ci] = myNextRes.second
            }

            if (ok) {
                for (ci in 0 until candCount) sumScores[ci] += sampleRes[ci]
                doneSamples++
            }
        }
        if (doneSamples == 0) return null

        val reRankedTop = (0 until candCount).map { ci ->
            val rec = ranked[ci]
            val laWp = sumScores[ci] / doneSamples.toFloat()
            val blended = (0.55f * laWp + 0.45f * rec.winProb).coerceIn(0.01f, 0.995f)
            MoveRecommendation(rec.move, blended, rec.rawQ, String.format("2步前瞻%.0f%%", laWp * 100f))
        }.sortedByDescending { it.winProb }
        return reRankedTop + ranked.drop(candCount)
    }

    /** 优先调用 AlphaDou 独立叫地主神经网络 (bid_sl.onnx, <2ms)，缺失时自动退回 50 组蒙特卡洛抽样 */
    fun evaluateBidMC(hand17: List<String>, numSamples: Int = 50, callThresh: Float = 0.00f, grabThresh: Float = 0.10f, isGrab: Boolean = false): PhaseDecision? {
        val valid = hand17.filter { it in CardRules.RANK_TO_COL }
        if (valid.size < 10) return null

        bidSlSession?.let { bSess ->
            // 对齐 BidModel.RealToOnehot: 4x15 行优先展平为 60 维 float32
            val cnt = valid.groupingBy { it }.eachCount()
            val x60 = FloatArray(60)
            for (col in 0 until 15) {
                val r = CardRules.RANK_ORDER[col]
                val c = min(4, cnt[r] ?: 0)
                for (row in 0 until c) x60[row * 15 + col] = 1f
            }
            val score = OnnxTensor.createTensor(env, FloatBuffer.wrap(x60), longArrayOf(1, 60)).use { xt ->
                bSess.run(mapOf("x" to xt)).use { res ->
                    @Suppress("UNCHECKED_CAST")
                    (res[0].value as Array<FloatArray>)[0][0]
                }
            }
            val wp = max(0.05f, min(0.98f, (kotlin.math.tanh(score * 2.5f) + 1f) / 2f))
            val act = if (isGrab) {
                if (score > grabThresh) "抢地主" else "不抢"
            } else {
                if (score > callThresh) "叫地主" else "不叫"
            }
            return PhaseDecision(act, wp, String.format("叫地主AI 评分 %+.3f", score),score)
        }

        val session = legacySessions["landlord"] ?: return null

        val myCnt = valid.groupingBy { it }.eachCount()
        val pool = mutableListOf<String>()
        for ((r, tot) in CardRules.FULL_DECK) {
            val rem = tot - (myCnt[r] ?: 0)
            repeat(max(0, rem)) { pool.add(r) }
        }
        if (pool.size < 3) return null

        val zero54 = FloatArray(54)
        val n17 = numOneHot(17, 17)
        val bomb0 = FloatArray(15).apply { this[0] = 1f }
        val xRows = mutableListOf<FloatArray>()
        val slices = mutableListOf<Pair<Int, Int>>()

        repeat(numSamples) {
            pool.shuffle(Random.Default)
            val btm3 = pool.take(3)
            val h20 = valid + btm3
            val outCnt = pool.drop(3).groupingBy { it }.eachCount()
            // 覆盖小单、小对、三带、长顺/连对/飞机等代表领出动作（共最多 16 个），避免漏掉最优开局
            val allLegal = CardRules.generateLegalMoves(h20, null)
            val picked = LinkedHashSet<Move>()
            allLegal.filter { it.type == "single" }.sortedBy { it.mainVal }.take(3).forEach { picked.add(it) }
            allLegal.filter { it.type == "pair" }.sortedBy { it.mainVal }.take(3).forEach { picked.add(it) }
            allLegal.filter { it.type in listOf("triple_1", "triple_2", "triple") }.sortedBy { it.mainVal }.take(4).forEach { picked.add(it) }
            allLegal.filter { it.type in listOf("straight", "pair_chain", "plane", "plane_1", "plane_2") }
                .sortedByDescending { it.cards.size }.take(6).forEach { picked.add(it) }
            val cands = if (picked.isNotEmpty()) picked.toList() else allLegal.take(14)
            if (cands.isNotEmpty()) {
                val prefix = concat(cardsTo54(h20), countsTo54(outCnt), zero54, zero54, zero54, n17, n17, bomb0)
                val st = xRows.size
                for (mv in cands) xRows.add(concat(prefix, cardsTo54(mv.cards)))
                slices.add(st to xRows.size)
            }
        }
        if (xRows.isEmpty()) return null

        val totalRows = xRows.size
        val xData = FloatArray(totalRows * 373)
        for (i in 0 until totalRows) System.arraycopy(xRows[i], 0, xData, i * 373, 373)
        val zData = FloatArray(totalRows * 5 * 162)

        val qArr = FloatArray(totalRows)
        OnnxTensor.createTensor(env, FloatBuffer.wrap(zData), longArrayOf(totalRows.toLong(), 5, 162)).use { zt ->
            OnnxTensor.createTensor(env, FloatBuffer.wrap(xData), longArrayOf(totalRows.toLong(), 373)).use { xt ->
                session.run(mapOf("z" to zt, "x" to xt)).use { res ->
                    @Suppress("UNCHECKED_CAST")
                    val raw = res[0].value as Array<FloatArray>
                    for (i in 0 until totalRows) qArr[i] = raw[i][0]
                }
            }
        }

        var sumWp = 0f
        for ((s, e) in slices) {
            var bestQ = -10f
            for (k in s until e) if (qArr[k] > bestQ) bestQ = qArr[k]
            sumWp += max(0.01f, min(0.99f, (bestQ + 1f) / 2f))
        }
        val meanWp = sumWp / slices.size
        val act = if (isGrab) {
            if (meanWp >= 0.70f) "抢地主" else "不抢"
        } else {
            if (meanWp >= 0.63f) "叫地主" else "不叫"
        }
        return PhaseDecision(act, meanWp, String.format("${numSamples}组底牌均胜率 %.1f%%", meanWp * 100f))
    }

    /** 估算起手最少出牌手数（与 PC 端 _estimate_hand_structure 保持一致：王炸->炸弹->顺子->连对->三带->对子/单张） */
    private fun estimateMinHands(handCounts: Map<Int, Int>): Int {
        val cnt = HashMap<Int, Int>(handCounts)
        var hands = 0

        // 1. 王炸
        if ((cnt[16] ?: 0) >= 1 && (cnt[17] ?: 0) >= 1) {
            cnt[16] = (cnt[16] ?: 0) - 1
            cnt[17] = (cnt[17] ?: 0) - 1
            hands += 1
        }

        // 2. 炸弹
        for (v in 3..15) {
            if ((cnt[v] ?: 0) == 4) {
                cnt[v] = 0
                hands += 1
            }
        }

        // 3. 顺子（优先提取长顺子，避免拆散超过一半的对子/三张）
        while (true) {
            var bestRun = emptyList<Int>()
            val cur = ArrayList<Int>()
            for (v in 3..14) {
                if ((cnt[v] ?: 0) >= 1) {
                    cur.add(v)
                    if (cur.size > bestRun.size) bestRun = ArrayList(cur)
                } else {
                    cur.clear()
                }
            }
            if (bestRun.size >= 5) {
                val brokenPairs = bestRun.count { (cnt[it] ?: 0) >= 2 }
                if (brokenPairs <= bestRun.size / 2) {
                    for (v in bestRun) cnt[v] = (cnt[v] ?: 0) - 1
                    hands += 1
                    continue
                }
            }
            break
        }

        // 4. 连对
        while (true) {
            var bestP = emptyList<Int>()
            val curP = ArrayList<Int>()
            for (v in 3..14) {
                if ((cnt[v] ?: 0) >= 2) {
                    curP.add(v)
                    if (curP.size > bestP.size) bestP = ArrayList(curP)
                } else {
                    curP.clear()
                }
            }
            if (bestP.size >= 3) {
                for (v in bestP) cnt[v] = (cnt[v] ?: 0) - 2
                hands += 1
            } else {
                break
            }
        }

        // 5. 三张、对子、单张结算（三张可免费带走 1 张小单或 1 个小对）
        val triples = (3..15).filter { (cnt[it] ?: 0) == 3 }
        val pairs = (3..15).filter { (cnt[it] ?: 0) == 2 }.toMutableList()
        val singles = (3..17).filter { (cnt[it] ?: 0) == 1 }.toMutableList()

        hands += triples.size
        var freeSlots = triples.size
        val lowSingles = singles.filter { it <= 12 }.toMutableList()
        val lowPairs = pairs.filter { it <= 11 }.toMutableList()
        while (freeSlots > 0 && (lowSingles.isNotEmpty() || lowPairs.isNotEmpty())) {
            if (lowSingles.isNotEmpty()) {
                singles.remove(lowSingles.removeAt(0))
            } else {
                pairs.remove(lowPairs.removeAt(0))
            }
            freeSlots -= 1
        }

        hands += pairs.size + singles.size
        return hands
    }

    /** 加倍阶段严选「几乎必胜局」评估（同步 PC 端 v65.20：高胜率 + 紧凑手数 + 硬控牌/炸弹，非必须一手走完） */
    fun evaluateDoubleNN(hand: List<String>, role: String, outside: Map<String, Int>, bottomCards: List<String>): PhaseDecision? {
        val recs = evaluate(
            hand = hand, rival = null, role = role, outsideCounts = outside,
            aligned15 = emptyList(), curLeft = emptyList(), curRight = emptyList(),
            leftPlayedAll = emptyList(), rightPlayedAll = emptyList(),
            leftN = if (role == "landlord_down") 20 else 17,
            rightN = if (role == "landlord_up") 20 else 17,
            bombNum = 0,
            bottomCards = bottomCards,
            enableSearch = false,
            isOpen = true
        )
        val topWp = recs.firstOrNull()?.winProb ?: return null
        val llDanger = if (role != "landlord") bottomCards.count { it in listOf("BJ", "SJ", "2") } else 0
        val adjWp = max(0.05f, min(0.99f, topWp - 0.06f * llDanger))

        val cntV = HashMap<Int, Int>()
        for (c in hand) {
            val v = CardRules.RANK_TO_VAL[c] ?: continue
            cntV[v] = (cntV[v] ?: 0) + 1
        }
        val minHands = estimateMinHands(cntV)
        val hasRocket = (cntV[16] ?: 0) >= 1 && (cntV[17] ?: 0) >= 1
        val bombCnt = (3..15).count { (cntV[it] ?: 0) == 4 }
        val bigCtrl = (cntV[15] ?: 0) + (cntV[16] ?: 0) + (cntV[17] ?: 0)
        val hasStrongCtrl = hasRocket || bombCnt >= 1 || bigCtrl >= 3

        val shouldDouble = if (role == "landlord") {
            (adjWp >= 0.84f && minHands <= 7 && hasStrongCtrl) ||
                (adjWp >= 0.90f && minHands <= 8)
        } else {
            (llDanger == 0 && adjWp >= 0.86f && minHands <= 6 && hasStrongCtrl) ||
                (llDanger == 0 && adjWp >= 0.91f && minHands <= 7)
        }

        val act = if (shouldDouble) "加倍" else "不加倍"
        val extra = if (llDanger > 0) "，地主底牌含${llDanger}张大牌" else ""
        val ctrlS = "${minHands}手/控牌${bigCtrl}" +
            (if (bombCnt > 0) "/炸${bombCnt}" else "") +
            (if (hasRocket) "/王炸" else "")
        return PhaseDecision(act, adjWp, String.format("严选加倍评估 %.1f%% (%s%s)", topWp * 100f, ctrlS, extra))
    }

    private fun concat(vararg arrs: FloatArray): FloatArray {
        val total = arrs.sumOf { it.size }
        val out = FloatArray(total)
        var pos = 0
        for (a in arrs) { System.arraycopy(a, 0, out, pos, a.size); pos += a.size }
        return out
    }

    fun close() {
        resnetSessions.values.forEach { it.close() }
        legacySessions.values.forEach { it.close() }
        adpSessions.values.forEach { it.close() }
        bidSlSession?.close()
        env.close()
    }
}
