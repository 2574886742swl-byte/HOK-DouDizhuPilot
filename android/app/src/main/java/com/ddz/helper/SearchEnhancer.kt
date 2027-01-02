package com.ddz.helper

import kotlin.math.max
import kotlin.math.min
import kotlin.random.Random

/**
 * 离线胜率强化搜索器（纯 Kotlin 零外部依赖）：
 * 1) 残局 PIMC + Alpha-Beta 精确求解（含地主明底牌强约束 + 农民配合让牌剪枝 + Zobrist 置换表 + 毫秒级超时保护）
 * 2) 中后期 2-Ply 博弈前瞻辅助（在 DouZero-WP 对前 2~3 个候选动作拿不准时，推演对手应手再评估）
 */
/** 记录各座位 (0=地主, 1=下家, 2=上家) 面对敌方大牌时选择过牌的软约束（仅统计敌对阵营，绝不误伤农民让队友） */
data class PassConstraints(
    val maxPassedSingle: IntArray = IntArray(3), // >= 14 (A/2/SJ)
    val maxPassedPair: IntArray = IntArray(3),   // >= 13 (K/A/2)
    val maxPassedBomb: IntArray = IntArray(3),
    val triples: IntArray = IntArray(3),
    val noLow: IntArray = IntArray(3),
    val high: Array<Set<Int>> = Array(3) { emptySet() },
    val bids: IntArray = IntArray(3)
) {
    fun hasAny() = (0..2).any { maxPassedSingle[it] + maxPassedPair[it] + maxPassedBomb[it] +
        triples[it] + noLow[it] > 0 || high[it].isNotEmpty() || bids[it] != 0 }
}

object SearchEnhancer {

    // 牌型编码（用于 Alpha-Beta 内核零字符串分配）
    private const val T_PASS = 0
    private const val T_SINGLE = 1
    private const val T_PAIR = 2
    private const val T_TRIPLE = 3
    private const val T_TRIPLE_1 = 4
    private const val T_TRIPLE_2 = 5
    private const val T_STRAIGHT = 6
    private const val T_PAIR_CHAIN = 7
    private const val T_PLANE = 8
    private const val T_PLANE_1 = 9
    private const val T_PLANE_2 = 10
    private const val T_QUAD_2 = 11
    private const val T_QUAD_2PAIR = 12
    private const val T_BOMB = 13
    private const val T_ROCKET = 14

    private class FastMove(
        val type: Int,
        val mainIdx: Int,
        val len: Int,
        val cards: IntArray
    )

    private val FAST_PASS = FastMove(T_PASS, 0, 0, IntArray(0))

    // 确定性 Zobrist 哈希表：zobrist[player 0..2][rank 0..14][count 0..4]
    private val zobrist = Array(3) { p ->
        val rng = Random(20261127L + p * 9973L)
        Array(15) { LongArray(5) { rng.nextLong() } }
    }
    private val zTurn = LongArray(3) { p -> Random(10007L + p * 31L).nextLong() }
    private val zLast = LongArray(3) { p -> Random(20011L + p * 37L).nextLong() }

    fun roleToIdx(role: String): Int = when (role) {
        "landlord" -> 0
        "landlord_down" -> 1
        else -> 2 // landlord_up
    }

    fun idxToRole(idx: Int): String = when (idx) {
        0 -> "landlord"
        1 -> "landlord_down"
        else -> "landlord_up"
    }

    private fun moveTypeToCode(type: String): Int = when (type) {
        "pass" -> T_PASS
        "single" -> T_SINGLE
        "pair" -> T_PAIR
        "triple" -> T_TRIPLE
        "triple_1" -> T_TRIPLE_1
        "triple_2" -> T_TRIPLE_2
        "straight" -> T_STRAIGHT
        "pair_chain" -> T_PAIR_CHAIN
        "plane" -> T_PLANE
        "plane_1" -> T_PLANE_1
        "plane_2" -> T_PLANE_2
        "quad_2" -> T_QUAD_2
        "quad_2pair" -> T_QUAD_2PAIR
        "bomb" -> T_BOMB
        "rocket" -> T_ROCKET
        else -> T_PASS
    }

    private fun toFastMove(mv: Move): FastMove {
        if (mv.type == "pass") return FAST_PASS
        val code = moveTypeToCode(mv.type)
        val mainIdx = if (code == T_ROCKET) 99 else (mv.mainVal - 3).coerceIn(0, 14)
        val arr = IntArray(mv.cards.size) { i -> CardRules.RANK_TO_COL[mv.cards[i]] ?: 0 }
        return FastMove(code, mainIdx, mv.length, arr)
    }

    /**
     * 按剩余牌池与地主明底牌约束，抽样构造三家完整手牌（player 0=地主, 1=下家, 2=上家）。
     * 若记牌器总数与对手余牌数不匹配（OCR 抖动），返回 null 跳过搜索。
     */
    private fun passPenalty(hands: Array<IntArray>, myIdx: Int, pc: PassConstraints): Double {
        var score = 0.0
        for (p in 0..2) {
            if (p == myIdx) continue
            val cards = hands[p]
            val size = cards.sum()
            val decay = if (size <= 10) 1.0 else if (size <= 14) 0.5 else 0.25
            var cost = 0.0
            for ((col,n) in cards.withIndex()) {
                val rank = col + 3
                if (pc.maxPassedSingle[p] in 14 until rank) cost += n * if (pc.maxPassedSingle[p] >= 15) 3.0 else 1.8
                if (n >= 2 && pc.maxPassedPair[p] in 11 until rank)
                    cost += if (pc.maxPassedPair[p] >= 13) 2.0 else if (size <= 8) 1.2 else 0.4
                if (n >= 3 && pc.triples[p] in 11 until rank) cost += 1.8
                if (n == 4 && pc.maxPassedBomb[p] in 1 until rank) cost += 4.5
                if (n > 0 && col in pc.high[p]) cost += .55
            }
            if (pc.maxPassedBomb[p] > 0 && cards[13] + cards[14] == 2) cost += 4.5
            if (pc.noLow[p] >= 10) cost += .45 * min(3,(0..5).count { cards[it] == 1 })
            score += decay * cost
        }
        fun big(p: Int) = hands[p][12] + hands[p][13] + hands[p][14]
        val (a,b) = (0..2).filter { it != myIdx }.sortedByDescending { pc.bids[it] }
        if (pc.bids[a] > pc.bids[b] && big(a) < big(b))
            score += if (big(a) > 0 || big(b) < 2) .5 else if (pc.bids[a]-pc.bids[b] >= 2) 1.6 else 1.0
        val mate = 3 - myIdx
        if (myIdx != 0 && pc.bids[mate] < 2 && big(0) < big(mate)) {
            if (big(0) == 0 && big(mate) >= 3) score += 2.0
            else if (hands[0].sum() >= hands[mate].sum()) score += .7
        }
        return score
    }

    fun sampleThreeHands(
        myHand: List<String>,
        role: String,
        outsideCounts: Map<String, Int>,
        leftN: Int,
        rightN: Int,
        remLandlordBottom: List<String>,
        rng: Random,
        passConstraints: PassConstraints? = null
    ): Array<IntArray>? {
        val myIdx = roleToIdx(role)
        val rightIdx = (myIdx + 1) % 3
        val leftIdx = (myIdx + 2) % 3

        val totalOut = outsideCounts.values.sum()
        if (totalOut != leftN + rightN || leftN <= 0 || rightN <= 0) return null

        val baseHands = Array(3) { IntArray(15) }
        for (c in myHand) {
            val col = CardRules.RANK_TO_COL[c] ?: return null
            baseHands[myIdx][col]++
        }

        val pool = mutableListOf<Int>()
        for (rIdx in 0 until 15) {
            val cnt = outsideCounts[CardRules.RANK_ORDER[rIdx]] ?: 0
            repeat(cnt) { pool.add(rIdx) }
        }

        val need = IntArray(3)
        need[rightIdx] = rightN
        need[leftIdx] = leftN

        // 若我方为农民，先把地主手里尚未打出的明底牌锁定进 player 0
        if (myIdx != 0 && remLandlordBottom.isNotEmpty()) {
            for (c in remLandlordBottom) {
                val col = CardRules.RANK_TO_COL[c] ?: continue
                val pos = pool.indexOf(col)
                if (pos >= 0 && need[0] > 0) {
                    pool.removeAt(pos)
                    baseHands[0][col]++
                    need[0]--
                }
            }
        }

        if (pool.size != need[rightIdx] + need[leftIdx]) return null

        // 软约束抽样：最多尝试 6 次随机分牌，优先选与“敌方过牌信息”冲突最小的合理发牌（绝不硬死锁）
        val tries = if (need[rightIdx] <= 0 || need[leftIdx] <= 0) 1 else if (passConstraints?.hasAny() == true) 8 else 6
        var bestHands: Array<IntArray>? = null
        var bestPen = Double.POSITIVE_INFINITY
        for (t in 0 until tries) {
            val hands = Array(3) { p -> baseHands[p].copyOf() }
            pool.shuffle(rng)
            var cursor = 0
            for (k in 0 until need[rightIdx]) hands[rightIdx][pool[cursor++]]++
            for (k in 0 until need[leftIdx]) hands[leftIdx][pool[cursor++]]++
            val pen = passPenalty(hands, myIdx, passConstraints ?: PassConstraints())
            if (pen < bestPen) {
                bestPen = pen
                bestHands = hands
                if (pen <= .01) break
            }
        }
        return bestHands
    }

    /**
     * 残局 PIMC + Alpha-Beta 精确搜索入口。
     * 仅在总余牌 <= 22 且三家各 <= 10 张、且尚未被 1步/2步必胜规则截胡时触发。
     * 超时或状态异常时返回 null，完全不影响原有 DouZero 排序。
     */
    fun solveEndgame(
        rankedRecs: List<MoveRecommendation>,
        hand: List<String>,
        rival: Move?,
        role: String,
        outsideCounts: Map<String, Int>,
        curLeft: List<String>,
        curRight: List<String>,
        leftN: Int,
        rightN: Int,
        remLandlordBottom: List<String>,
        budgetMs: Long = 700L,
        passConstraints: PassConstraints? = null
    ): List<MoveRecommendation>? {
        val totalCards = hand.size + leftN + rightN
        if (rankedRecs.size < 2 || totalCards > 26 || hand.size > 12 || leftN > 12 || rightN > 12) return null
        if (rankedRecs[0].winProb >= 0.998f) return null // 1步绝杀或2步必胜已锁定

        val myIdx = roleToIdx(role)
        val isMyLandlord = (myIdx == 0)
        val rivalFast = if (rival == null || rival.type == "pass") null else toFastMove(rival)
        val lastPlayerInit = when {
            rivalFast == null -> myIdx
            curLeft.isNotEmpty() -> (myIdx + 2) % 3
            curRight.isNotEmpty() -> (myIdx + 1) % 3
            else -> (myIdx + 2) % 3
        }

        // 若地主剩余手牌全为已知明底牌，三家牌完全明朗，只需 1 组精确求解
        val llNNow = if (role == "landlord_down") leftN else if (role == "landlord_up") rightN else 0
        val exactKnown = (role != "landlord" && llNNow in 1..3 && remLandlordBottom.size == llNNow)
        val numSamples = when {
            exactKnown -> 1
            totalCards <= 16 -> 32
            totalCards <= 21 -> 24
            else -> 16
        }

        val topK = if (totalCards <= 16) rankedRecs.size else 4
        val candIndices = LinkedHashSet<Int>()
        for (i in 0 until min(topK, rankedRecs.size)) candIndices.add(i)
        val passIdx = rankedRecs.indexOfFirst { it.move.type == "pass" }
        if (passIdx >= 0) candIndices.add(passIdx)
        val candList = candIndices.toList()
        val fastCands = candList.map { toFastMove(rankedRecs[it].move) }

        val wins = IntArray(candList.size)
        val done = IntArray(candList.size)
        val deadline = System.nanoTime() + budgetMs * 1_000_000L
        val rng = Random(hand.hashCode().toLong() * 31L + totalCards)
        var completedSamples = 0

        // 同一次决策中，相同牌局及出牌权可跨采样复用。每次决策结束后释放。
        val tt = HashMap<Long, Byte>(2048)
        for (s in 0 until numSamples) {
            if (System.nanoTime() > deadline) break
            val hands = sampleThreeHands(hand, role, outsideCounts, leftN, rightN, remLandlordBottom, rng, passConstraints) ?: return null
            val lens = intArrayOf(hands[0].sum(), hands[1].sum(), hands[2].sum())
            if (tt.size >= 40000) tt.clear()
            val ctx = SearchCtx(hands, lens, deadline, maxNodes = 80_000, tt = tt)

            val sampleWins = BooleanArray(candList.size)
            var sampleAllValid = true
            for (ci in candList.indices) {
                if (System.nanoTime() > deadline) { sampleAllValid = false; break }
                val fm = fastCands[ci]
                val myWin: Boolean
                if (fm.type == T_PASS) {
                    val v = alphaBeta(ctx, (myIdx + 1) % 3, lastPlayerInit, rivalFast, -1, 1)
                    if (ctx.aborted) { sampleAllValid = false; break }
                    myWin = if (isMyLandlord) (v > 0) else (v < 0)
                } else {
                    applyMove(hands[myIdx], lens, myIdx, fm)
                    val v = if (lens[myIdx] == 0) {
                        if (isMyLandlord) 1 else -1
                    } else {
                        alphaBeta(ctx, (myIdx + 1) % 3, myIdx, fm, -1, 1)
                    }
                    undoMove(hands[myIdx], lens, myIdx, fm)
                    if (ctx.aborted) { sampleAllValid = false; break }
                    myWin = if (isMyLandlord) (v > 0) else (v < 0)
                }
                sampleWins[ci] = myWin
            }
            // 仅当本组发牌的所有候选均完整算完时才原子提交，避免半途超时导致各候选样本集不一致
            if (sampleAllValid) {
                for (ci in candList.indices) {
                    done[ci]++
                    if (sampleWins[ci]) wins[ci]++
                }
                completedSamples++
            }
        }

        val minNeeded = if (exactKnown) 1 else 3
        if (completedSamples < minNeeded) return null

        // 将精确胜率与神经网络打分融合，100% 必胜动作直接置顶
        val updated = rankedRecs.mapIndexed { origIdx, rec ->
            val pos = candList.indexOf(origIdx)
            if (pos < 0 || done[pos] < minNeeded) {
                (rec.winProb - 0.5f) to rec
            } else {
                val exactRate = wins[pos].toFloat() / done[pos].toFloat()
                val isGuaranteed = exactKnown && exactRate >= .999f
                val weight = if (isMyLandlord || exactKnown) {
                    if (done[pos] >= 24) .65f else min(.65f,.30f+.015f*done[pos])
                } else if (done[pos] >= 24) .45f else min(.45f,.25f+.01f*done[pos])
                val blendedWp = if (isGuaranteed) .998f else
                    (weight * exactRate + (1f - weight) * rec.winProb).coerceIn(.01f,.99f)
                val sortKey = if (isGuaranteed) 20f + rec.winProb else blendedWp * 10f
                val tag = if (isGuaranteed) {
                    if (exactKnown) "残局明牌精算必胜" else "残局精算必胜(${done[pos]}局)"
                } else {
                    String.format("残局精算%.0f%%(%d局)", exactRate * 100f, done[pos])
                }
                sortKey to MoveRecommendation(rec.move, blendedWp, rec.rawQ, "$tag | ${rec.note}")
            }
        }
        return updated.sortedByDescending { it.first }.map { it.second }
    }

    private class SearchCtx(
        val hands: Array<IntArray>,
        val lens: IntArray,
        val deadline: Long,
        val maxNodes: Int,
        val tt: HashMap<Long, Byte>,
        var nodes: Int = 0,
        var aborted: Boolean = false
    )

    private fun applyMove(h: IntArray, lens: IntArray, p: Int, mv: FastMove) {
        for (c in mv.cards) h[c]--
        lens[p] -= mv.cards.size
    }

    private fun undoMove(h: IntArray, lens: IntArray, p: Int, mv: FastMove) {
        for (c in mv.cards) h[c]++
        lens[p] += mv.cards.size
    }

    private fun computeHash(ctx: SearchCtx, cur: Int, lastP: Int, rival: FastMove?): Long {
        var h = zTurn[cur] xor zLast[lastP]
        for (p in 0 until 3) {
            val hp = ctx.hands[p]
            val zp = zobrist[p]
            for (r in 0 until 15) {
                val c = hp[r]
                if (c > 0) h = h xor zp[r][c]
            }
        }
        if (rival != null && cur != lastP) {
            val rKey = (rival.type.toLong() shl 16) or (rival.mainIdx.toLong() shl 8) or rival.len.toLong()
            h = h xor (rKey * -7046029254386353131L)
        }
        return h
    }

    /**
     * 极小极大 Alpha-Beta：地主 (0) 最大化 (+1 胜)，农民 (1, 2) 最小化 (-1 胜)。
     */
    private fun alphaBeta(
        ctx: SearchCtx,
        cur: Int,
        lastPlayer: Int,
        rivalMove: FastMove?,
        alphaIn: Int,
        betaIn: Int
    ): Int {
        if (++ctx.nodes > ctx.maxNodes) { ctx.aborted = true; return 0 }
        if ((ctx.nodes and 255) == 0 && System.nanoTime() > ctx.deadline) { ctx.aborted = true; return 0 }

        val effectiveRival = if (cur == lastPlayer) null else rivalMove
        val hash = computeHash(ctx, cur, lastPlayer, effectiveRival)
        ctx.tt[hash]?.let { return it.toInt() }

        val hand = ctx.hands[cur]
        val curLen = ctx.lens[cur]
        val moves = genFastMoves(hand, curLen, effectiveRival, cur, lastPlayer)

        val isMax = (cur == 0)
        // 1 步直接出完绝杀剪枝
        for (m in moves) {
            if (m.type != T_PASS && m.cards.size == curLen) {
                val res = if (isMax) 1 else -1
                if (ctx.tt.size < 40_000) ctx.tt[hash] = res.toByte()
                return res
            }
        }

        var alpha = alphaIn
        var beta = betaIn
        var best = if (isMax) -1 else 1
        val nextP = (cur + 1) % 3

        for (m in moves) {
            val score = if (m.type == T_PASS) {
                alphaBeta(ctx, nextP, lastPlayer, effectiveRival, alpha, beta)
            } else {
                applyMove(hand, ctx.lens, cur, m)
                val v = alphaBeta(ctx, nextP, cur, m, alpha, beta)
                undoMove(hand, ctx.lens, cur, m)
                v
            }
            if (ctx.aborted) return 0
            if (isMax) {
                if (score > best) best = score
                if (best > alpha) alpha = best
                if (alpha >= beta || best == 1) break
            } else {
                if (score < best) best = score
                if (best < beta) beta = best
                if (alpha >= beta || best == -1) break
            }
        }

        if (!ctx.aborted && ctx.tt.size < 40_000) ctx.tt[hash] = best.toByte()
        return best
    }

    /**
     * 高速合法着法生成器（IntArray(15) 零字符串分配，内置着法排序加速剪枝）。
     */
    private fun genFastMoves(
        h: IntArray,
        curLen: Int,
        rival: FastMove?,
        cur: Int,
        lastPlayer: Int
    ): List<FastMove> {
        val out = ArrayList<FastMove>(24)
        val target = rival?.type ?: 0
        val rivalMain = rival?.mainIdx ?: -1
        val rivalLen = rival?.len ?: 0

        // 农民看到队友控权时，优先尝试让牌（大幅加速剪枝）
        val farmerPassFirst = (rival != null && cur != 0 && lastPlayer != 0)
        if (farmerPassFirst) out.add(FAST_PASS)

        // 1. 顺子 / 连对 / 飞机（优先出多张牌，利于残局快速清牌）
        if (target == 0 || target == T_STRAIGHT) {
            var r = 0
            while (r <= 7) {
                if (h[r] >= 1) {
                    var end = r
                    while (end < 11 && h[end + 1] >= 1) end++
                    val maxL = end - r + 1
                    if (maxL >= 5) {
                        if (target == T_STRAIGHT) {
                            if (maxL >= rivalLen) {
                                for (st in r..(end - rivalLen + 1)) {
                                    if (st > rivalMain) {
                                        out.add(FastMove(T_STRAIGHT, st, rivalLen, IntArray(rivalLen) { st + it }))
                                    }
                                }
                            }
                        } else {
                            for (l in maxL downTo 5) {
                                for (st in r..(end - l + 1)) {
                                    out.add(FastMove(T_STRAIGHT, st, l, IntArray(l) { st + it }))
                                }
                            }
                        }
                    }
                    r = end + 1
                } else r++
            }
        }

        if (target == 0 || target == T_PAIR_CHAIN) {
            var r = 0
            while (r <= 9) {
                if (h[r] >= 2) {
                    var end = r
                    while (end < 11 && h[end + 1] >= 2) end++
                    val maxL = end - r + 1
                    if (maxL >= 3) {
                        if (target == T_PAIR_CHAIN) {
                            if (maxL >= rivalLen) {
                                for (st in r..(end - rivalLen + 1)) {
                                    if (st > rivalMain) {
                                        val arr = IntArray(rivalLen * 2) { st + it / 2 }
                                        out.add(FastMove(T_PAIR_CHAIN, st, rivalLen, arr))
                                    }
                                }
                            }
                        } else {
                            for (l in maxL downTo 3) {
                                for (st in r..(end - l + 1)) {
                                    val arr = IntArray(l * 2) { st + it / 2 }
                                    out.add(FastMove(T_PAIR_CHAIN, st, l, arr))
                                }
                            }
                        }
                    }
                    r = end + 1
                } else r++
            }
        }

        // 2. 飞机（最多 2~3 连三张，残局极少更长）
        if (target == 0 || target == T_PLANE || target == T_PLANE_1 || target == T_PLANE_2) {
            var r = 0
            while (r <= 10) {
                if (h[r] >= 3) {
                    var end = r
                    while (end < 11 && h[end + 1] >= 3) end++
                    val maxK = end - r + 1
                    if (maxK >= 2) {
                        val kRange = if (target != 0) listOf(rivalLen).filter { it in 2..maxK } else (maxK downTo 2).toList()
                        for (k in kRange) {
                            for (st in r..(end - k + 1)) {
                                if (target != 0 && st <= rivalMain) continue
                                val base = IntArray(k * 3) { st + it / 3 }
                                if (target == 0 || target == T_PLANE) out.add(FastMove(T_PLANE, st, k, base))
                                if ((target == 0 || target == T_PLANE_1) && curLen >= k * 4) {
                                    val singles = IntArray(15)
                                    var sn = 0
                                    for (c in 0 until 15) if (c < st || c >= st + k) repeat(min(2, h[c])) { if (sn < 8) singles[sn++] = c }
                                    if (k == 2 && sn >= 2) {
                                        for (a in 0 until sn) for (b in a + 1 until sn) {
                                            if (a > 0 && singles[a] == singles[a - 1]) continue
                                            if (b > a + 1 && singles[b] == singles[b - 1]) continue
                                            val arr = IntArray(8)
                                            System.arraycopy(base, 0, arr, 0, 6)
                                            arr[6] = singles[a]; arr[7] = singles[b]
                                            out.add(FastMove(T_PLANE_1, st, 2, arr))
                                        }
                                    }
                                }
                                if ((target == 0 || target == T_PLANE_2) && curLen >= k * 5) {
                                    val pairs = IntArray(13)
                                    var pn = 0
                                    for (c in 0 until 13) if ((c < st || c >= st + k) && h[c] >= 2) pairs[pn++] = c
                                    if (k == 2 && pn >= 2) {
                                        for (a in 0 until pn) for (b in a + 1 until pn) {
                                            val arr = IntArray(10)
                                            System.arraycopy(base, 0, arr, 0, 6)
                                            arr[6] = pairs[a]; arr[7] = pairs[a]; arr[8] = pairs[b]; arr[9] = pairs[b]
                                            out.add(FastMove(T_PLANE_2, st, 2, arr))
                                        }
                                    }
                                }
                            }
                        }
                    }
                    r = end + 1
                } else r++
            }
        }

        // 3. 三带一 / 三带二 / 三不带
        if (target == 0 || target == T_TRIPLE || target == T_TRIPLE_1 || target == T_TRIPLE_2) {
            for (r in 0 until 13) {
                if (h[r] < 3) continue
                if (target != 0 && r <= rivalMain) continue
                if (target == 0 || target == T_TRIPLE_2) {
                    for (k in 0 until 13) if (k != r && h[k] >= 2) {
                        out.add(FastMove(T_TRIPLE_2, r, 1, intArrayOf(r, r, r, k, k)))
                    }
                }
                if (target == 0 || target == T_TRIPLE_1) {
                    for (k in 0 until 15) if (k != r && h[k] >= 1) {
                        out.add(FastMove(T_TRIPLE_1, r, 1, intArrayOf(r, r, r, k)))
                    }
                }
                if (target == 0 || target == T_TRIPLE) {
                    out.add(FastMove(T_TRIPLE, r, 1, intArrayOf(r, r, r)))
                }
            }
        }

        // 4. 对子
        if (target == 0 || target == T_PAIR) {
            for (r in 0 until 13) {
                if (h[r] >= 2 && (target == 0 || r > rivalMain)) {
                    out.add(FastMove(T_PAIR, r, 1, intArrayOf(r, r)))
                }
            }
        }

        // 5. 单张
        if (target == 0 || target == T_SINGLE) {
            for (r in 0 until 15) {
                if (h[r] >= 1 && (target == 0 || r > rivalMain)) {
                    out.add(FastMove(T_SINGLE, r, 1, intArrayOf(r)))
                }
            }
        }

        // 6. 四带二 / 四带两对
        if (target == 0 || target == T_QUAD_2 || target == T_QUAD_2PAIR) {
            for (q in 0 until 13) {
                if (h[q] != 4 || (target != 0 && q <= rivalMain)) continue
                if (target == 0 || target == T_QUAD_2) {
                    val kickers = IntArray(16)
                    var kn = 0
                    for (c in 0 until 15) if (c != q) repeat(min(2, h[c])) { if (kn < 8) kickers[kn++] = c }
                    for (a in 0 until kn) for (b in a + 1 until kn) {
                        if (a > 0 && kickers[a] == kickers[a - 1]) continue
                        if (b > a + 1 && kickers[b] == kickers[b - 1]) continue
                        out.add(FastMove(T_QUAD_2, q, 1, intArrayOf(q, q, q, q, kickers[a], kickers[b])))
                    }
                }
                if (target == 0 || target == T_QUAD_2PAIR) {
                    val pairs = IntArray(13)
                    var pn = 0
                    for (c in 0 until 13) if (c != q && h[c] >= 2) pairs[pn++] = c
                    for (a in 0 until pn) for (b in a + 1 until pn) {
                        out.add(FastMove(T_QUAD_2PAIR, q, 1, intArrayOf(q, q, q, q, pairs[a], pairs[a], pairs[b], pairs[b])))
                    }
                }
            }
        }

        // 7. 炸弹与王炸
        if (target != T_ROCKET) {
            for (b in 0 until 13) {
                if (h[b] == 4 && (target != T_BOMB || b > rivalMain)) {
                    out.add(FastMove(T_BOMB, b, 1, intArrayOf(b, b, b, b)))
                }
            }
            if (h[13] >= 1 && h[14] >= 1) {
                out.add(FastMove(T_ROCKET, 99, 1, intArrayOf(13, 14)))
            }
        }

        // 非队友控权时，Pass 放最后
        if (rival != null && !farmerPassFirst) out.add(FAST_PASS)
        return out
    }
}
