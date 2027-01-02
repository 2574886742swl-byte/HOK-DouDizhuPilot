package com.ddz.helper

internal object GameChecks {
    fun validCards(cards: List<String>) = cards.groupingBy { it }.eachCount()
        .all { (r, n) -> n <= (CardRules.FULL_DECK[r] ?: 0) }

    fun playable(cards: List<String>) = cards.isNotEmpty() && validCards(cards) && CardRules.classifyMove(cards) != null

    fun same(a: List<String>, b: List<String>) =
        a.size == b.size && a.groupingBy { it }.eachCount() == b.groupingBy { it }.eachCount()

    fun error(hand: List<String>, outside: Map<String, Int>? = null, expected: List<String>? = null): String? {
        if (hand.size !in 1..20) return "手牌数量异常"
        for ((rank, count) in hand.groupingBy { it }.eachCount()) {
            val max = CardRules.FULL_DECK[rank] ?: return "未知牌点"
            if (count > max) return "牌点超限 $rank"
            if (count + (outside?.get(rank) ?: 0) > max) return "记牌器冲突 $rank"
        }
        if (hand.zipWithNext().any { (a,b) -> CardRules.RANK_TO_VAL.getValue(a) < CardRules.RANK_TO_VAL.getValue(b) })
            return "手牌顺序异常"
        if (expected != null && !same(expected, hand)) return "余牌不符，应剩 ${expected.size} 张"
        return null
    }

    fun opening(hand: List<String>, landlord: Boolean) =
        hand.size == (if (landlord) 20 else 17) && error(hand) == null

    fun selection(stillMine: Boolean, passOnly: Boolean, passed: Boolean, corrected: Boolean,
                  sameHand: Boolean, sameButton: Boolean): Verification? {
        if (!stillMine && !passOnly) return null
        if (passed || passOnly || corrected || !sameHand || !sameButton) return Verification.FAILED
        return Verification.RETRY
    }

    fun bottom(bid: List<String>, hand: List<String>): List<String> {
        if (bid.size != 17 || hand.size != 20 || !validCards(hand)) return emptyList()
        return CardRules.removeCards(hand,bid).takeIf { it.size == 3 }
            ?.sortedByDescending { CardRules.RANK_TO_VAL[it] }.orEmpty()
    }

    // 只在外牌数量可信时调用。过桥时敌人也可能出牌，递归下界必须随之下降。
    fun guaranteed(hand: List<String>, rival: Move?, outside: Map<String, Int>, enemyMin: Int,
                   preferBomb: Boolean = false): Move? {
        if (hand.size !in 1..14 || enemyMin <= 0) return null
        val memo = HashMap<Pair<List<String>, Int>, Move?>()
        val mayBomb = outside.values.any { it >= 4 } ||
            ((outside["BJ"] ?: 0) > 0 && (outside["SJ"] ?: 0) > 0)
        val byPriority = compareByDescending<Move> { (it.type in listOf("bomb","rocket")) == preferBomb }
            .thenByDescending { it.cards.size }
        val deadline = System.nanoTime() + 80_000_000L
        fun free(cards: List<String>, floor: Int): Move? {
            if (cards.isEmpty() || System.nanoTime() > deadline) return null
            val key = cards to floor
            if (memo.containsKey(key)) return memo[key]
            CardRules.classifyMove(cards)?.let { return it }
            val moves = CardRules.generateLegalMoves(cards, null)
            val controls = moves.filter { CardRules.isUnbeatable(it, outside) }.sortedWith(byPriority)
            for (m in controls) {
                if (free(CardRules.removeCards(cards, m.cards), floor) != null) {
                    memo[key] = m
                    return m
                }
            }
            if (!mayBomb && floor > 1 && controls.isNotEmpty()) {
                for (m in moves) {
                    if (m.type !in listOf("single","pair","triple") || m.cards.size >= floor || m in controls) continue
                    for (c in controls) {
                        if (c.type != m.type || c.mainVal <= m.mainVal) continue
                        if (outside.any { (r,n) -> n >= c.cards.size && (CardRules.RANK_TO_VAL[r] ?: 0) >= c.mainVal }) continue
                        val rest = CardRules.removeCards(cards, m.cards + c.cards)
                        if (rest.size == cards.size - m.cards.size - c.cards.size &&
                            free(rest, floor - m.cards.size) != null) {
                            memo[key] = m
                            return m
                        }
                    }
                }
            }
            memo[key] = null
            return null
        }
        if (rival == null || rival.type == "pass") return free(hand, enemyMin)
        val legal = CardRules.generateLegalMoves(hand, rival).filter { it.type != "pass" }
        return legal.firstOrNull { it.cards.size == hand.size } ?: legal.sortedWith(byPriority).firstOrNull {
            CardRules.isUnbeatable(it, outside) && free(CardRules.removeCards(hand, it.cards), enemyMin) != null
        }
    }
}

internal enum class Verification { CONFIRMED, FAILED, PENDING_FINAL, RETRY }

internal class NavigationGate {
    var failures = 0
        private set
    var matches = 0
        private set
    private var swaps = 0
    private var rounds = 0
    private var pending: String? = null
    private var nextTry = 0L
    private var matchUntil = 0L
    private var swapUntil = 0L
    private var lastFailed = ""
    fun reset() {
        pending = null
        matches = 0
        rounds = 0
        swaps = 0
        matchUntil = 0
        swapUntil = 0
        failures = 0
        nextTry = 0
    }
    enum class Action { WAIT, TAP, BACK, RESTART, PAUSE }
    fun observe(id: String?, now: Long): Action {
        if (id == null || now < nextTry || (id == "ddz_lobby" && now < matchUntil) ||
            (id == "main_lobby_swap" && now < swapUntil)) {
            pending = null
            return Action.WAIT
        }
        if (pending != id) {
            pending = id
            return Action.WAIT
        }
        pending = null
        if (id != "main_lobby_swap") swaps = 0
        if (id == "main_lobby_swap" && swaps >= 4) {
            swaps = 0
            swapUntil = now + 60_000
            return Action.PAUSE
        }
        if (id == "ddz_lobby" && matches >= 6) {
            matches = 0
            if (++rounds >= 2) {
                reset()
                return Action.RESTART
            }
            matchUntil = now + 90_000
            return Action.BACK
        }
        return Action.TAP
    }
    fun sent(id: String, ok: Boolean, now: Long) {
        if (!ok) {
            failures = if (lastFailed == id) failures + 1 else 1
            lastFailed = id
            nextTry = now + 1500L * failures.coerceAtMost(7)
            return
        }
        failures = 0
        matches = if (id == "ddz_lobby") matches + 1 else 0
        if (id == "main_lobby_swap") swaps++
        nextTry = now + if (id in listOf("ddz_lobby","start_game","main_lobby_ddz")) 6000L else 2500L
    }
}
