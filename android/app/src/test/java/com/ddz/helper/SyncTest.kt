package com.ddz.helper

import org.junit.Assert.*
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

class SyncTest {
    val none=emptyList<String>()
    val t=GameStateTracker()
    val a=listOf("A")
    val b=listOf("2")
    val c=listOf("BJ")
    val hand="2 A A K Q J 10 10 9 8 8 5 5 4 3 3 3".split(" ")
    @Test fun countAndOrder() {
        assertTrue(GameChecks.opening(hand,false))
        assertFalse(GameChecks.opening(hand,true))
        assertFalse(GameChecks.opening(hand.reversed(),false))
        assertFalse(GameChecks.opening(hand.drop(1)+listOf("?"),false))
        assertFalse(GameChecks.opening(List(17){"Q"},false))
        assertNotNull(GameChecks.error(hand,mapOf("A" to 3)))
        assertNotNull(GameChecks.error(hand,expected=hand.drop(1)))
        assertNotNull(GameChecks.error(emptyList()))
        assertNull(GameChecks.error(hand))
    }
    @Test fun bottomDelta() {
        t.bidHand=hand
        assertEquals(listOf("BJ","9","6"),t.resolveBottom("landlord",c+listOf("9","6")+hand,listOf("Q","3","A")))
        t.reset()
        assertTrue(t.resolveBottom("landlord",hand,none).isEmpty())
        assertTrue(GameChecks.bottom(hand,hand.dropLast(1)+listOf("6","6","6","6")).isEmpty())
    }
    @Test fun history() {
        assertEquals(emptyList<List<String>>(),t.resnetActions(none,none,"landlord"))
        assertEquals(listOf(a),t.resnetActions(none,a,"landlord_down"))
        assertEquals(listOf(none,a),t.resnetActions(none,a,"landlord_up"))
        t.commitRound(none,none,"landlord")
        t.recordMyPlay(a,hand)
        repeat(3) { assertEquals(listOf(a,b,c),t.resnetActions(b,c,"landlord")) }
        assertEquals(listOf(a),t.actionSeq32)
        assertEquals(listOf(a,none,none),t.resnetActions(none,none,"landlord"))
        assertEquals(listOf(a,b,c),t.buildAligned15(b,c).takeLast(3))
        repeat(16) {
            t.commitRound(b,c,"landlord")
            t.recordMyPlay(none,none)
        }
        assertEquals(32,t.actionSeq32.size)
        assertEquals(listOf(b,c,none),t.actionSeq32.takeLast(3))
        t.reset()
        assertNull(t.expected)
        assertTrue(t.actionSeq32.isEmpty())
    }
    @Test fun passes() {
        t.observe(hand,listOf("7","9"),none)
        assertTrue(t.leftPlayedAll.isEmpty())
        t.observe(hand,listOf("7"),none)
        t.commitRound(none,listOf("7"),"landlord")
        t.recordMyPlay(none,hand)
        t.observe(none,listOf("7"),none,false)
        assertEquals(1,t.leftPlayedAll.size)
        t.observe(hand,listOf("7"),none)
        assertEquals(2,t.leftPlayedAll.size)
        t.observe(hand,listOf("7","7"),none)
        assertEquals(3,t.leftPlayedAll.size)
    }
    @Test fun recovered() {
        t.reconcileCounterDelta(mapOf("2" to 1,"BJ" to 1,"3" to 2),2,2)
        t.commitRound(none,none,"landlord")
        t.recordMyPlay(a,hand)
        t.observe(hand,c,none)
        assertEquals("right" to b,t.reconcileCounterDelta(mapOf("3" to 2),1,1))
        assertEquals(listOf(a,b,c),t.resnetActions(none,c,"landlord"))
        assertEquals(listOf(a,b,c),t.buildAligned15(none,c).takeLast(3))
        t.commitRound(none,c,"landlord")
        assertEquals(listOf(a,b,c),t.actionSeq32)
        assertEquals(0,t.getPassConstraints("landlord").maxPassedSingle[1])
    }
    @Test fun bridge() {
        val ll=GameChecks.guaranteed(listOf("3","6","J","K","2"),null,mapOf("J" to 2,"4" to 1),1)
        assertNotEquals(listOf("3"),ll?.cards)
        val up=GameChecks.guaranteed(listOf("6","9","J","A","2"),null,mapOf("8" to 1,"K" to 1),2)
        assertNotEquals(listOf("6"),up?.cards)
        assertNotNull(GameChecks.guaranteed(listOf("4","J","J","2"),null,mapOf("A" to 1,"K" to 1),2))
    }
    @Test fun knownSearch() {
        val h=listOf("6","9","J","A","2")
        val r=CardRules.generateLegalMoves(h,null).map { MoveRecommendation(it,.5f,0f,"") }
        val solved=SearchEnhancer.solveEndgame(r,h,null,"landlord_up",
            mapOf("8" to 2,"K" to 1,"7" to 1),none,none,2,2,listOf("8","K"),3000)
        assertNotNull(solved)
        assertEquals(.998f,solved!!.first().winProb)
        assertNotEquals(listOf("6"),solved.first().move.cards)
    }
    @Test fun samplingIsNotProof() {
        val h=listOf("SJ","BJ","A")
        val r=CardRules.generateLegalMoves(h,null).map { MoveRecommendation(it,.5f,0f,"") }
        val solved=SearchEnhancer.solveEndgame(r,h,null,"landlord",
            mapOf("8" to 2,"K" to 1,"7" to 1),none,none,2,2,none,3000)
        assertNotNull(solved)
        assertTrue(solved!!.none { "必胜" in it.note })
    }
    @Test fun nav() {
        val g=NavigationGate()
        val id="ddz_lobby"
        var now=0L
        fun next():NavigationGate.Action {
            now+=12000
            assertEquals(NavigationGate.Action.WAIT,g.observe(id,now))
            return g.observe(id,now+250)
        }
        repeat(14) {
            assertEquals(NavigationGate.Action.TAP,next())
            g.sent(id,false,now)
        }
        assertEquals(0,g.matches)
        repeat(2) { round ->
            repeat(6) {
                assertEquals(NavigationGate.Action.TAP,next())
                g.sent(id,true,now)
            }
            assertEquals(6,g.matches)
            assertEquals(if(round==0) NavigationGate.Action.BACK else NavigationGate.Action.RESTART,next())
            if(round==0) assertEquals(NavigationGate.Action.WAIT,g.observe(id,now+5000))
            now+=91000
        }
    }
    @Test fun whiteScreen() {
        val p=IntArray(1024*460) { -1 }
        assertTrue(FrameSignals.whitePage(p))
        assertFalse(FrameSignals.hasQr(p,1024,460))
        fun marker(x:Int,y:Int) {
            for (i in -14..14) for (j in -14..14)
                if (maxOf(kotlin.math.abs(i),kotlin.math.abs(j)) !in 6..9)
                    p[(y+i)*1024+x+j]=0
        }
        marker(400,100)
        assertFalse(FrameSignals.hasQr(p,1024,460))
        marker(600,100)
        marker(400,300)
        assertTrue(FrameSignals.hasQr(p,1024,460))
    }
    private val fixtures = File(System.getenv("DDZ_CASES") ?: "../yolo_dataset/hard_cases")
    private fun signals() = FrameSignals(File("src/main/assets/bottom_ranks.bin").inputStream())
    private fun pixels(f: File) = FixturePixels.read(f)
    @Test fun realBottom() {
        assumeTrue(fixtures.isDirectory)
        val vision=signals()
        for ((id,cards) in mapOf("061903" to "8 3 9","072029" to "SJ 9 6","092416" to "7 3 A",
            "095136" to "4 A 5","102321" to "4 7 SJ")) {
            val p=pixels(fixtures.listFiles()!!.first { it.name.startsWith("hard_20270102_"+id+"_") })
            assertEquals(id,cards.split(" "),vision.bottom(p))
        }
    }
    @Test fun lobby() {
        val path=File(System.getProperty("user.home"),"Documents/MuMu共享文件夹/Screenshots/MuMu-20270102-050543-717.png")
        assumeTrue(path.exists())
        val xy=signals().rightEntry(pixels(path))
        assertNotNull(xy)
        assertTrue(xy!!.first*1600 in 1015f..1095f && xy.second*720 in 461f..479f)
    }
    @Test fun corrections() {
        assertEquals(Verification.FAILED,GameChecks.selection(true,false,true,false,true,true))
        assertEquals(Verification.FAILED,GameChecks.selection(true,false,false,true,true,true))
        assertEquals(Verification.FAILED,GameChecks.selection(true,false,false,false,false,true))
        assertEquals(Verification.FAILED,GameChecks.selection(true,false,false,false,true,false))
        assertEquals(Verification.RETRY,GameChecks.selection(true,false,false,false,true,true))
        assertNull(GameChecks.selection(false,false,true,false,true,true))
    }
    @Test fun realBids() {
        val dir=File(System.getProperty("user.home"),"Documents/MuMu共享文件夹/Screenshots")
        assumeTrue(dir.exists() && fixtures.exists())
        fun band(f:File):Boolean {
            val px=pixels(f)
            return FrameSignals.handBand(IntArray(588*36){ px[(391+it/588)*1024+218+it%588] })
        }
        for (stamp in listOf("20261129-145934-657","20261129-150316-440","20261129-150534-157","20261202-113424-443","20261202-113700-895"))
            assertTrue(stamp,band(File(dir,"MuMu-"+stamp+".png")))
        val ids="130121 130150 132426 132455 133454 135712 135741 140636 140706 141601 152923".split(" ")
        for (id in ids) assertFalse(id,band(fixtures.listFiles()!!.first { it.name.startsWith("hard_20270102_"+id+"_") }))
    }
    @Test fun bombFrames() {
        assumeTrue(fixtures.exists())
        for (id in listOf("072029","092416","102321")) {
            val p=pixels(fixtures.listFiles()!!.first { it.name.startsWith("hard_20270102_"+id+"_") })
            fun ratio(x:Int,y:Int,w:Int,h:Int,valid:(Int)->Boolean) =
                (0 until w*h).count { valid(p[(y+it/w)*1024+x+it%w]) }.toFloat()/(w*h)
            fun yellow(c:Int):Boolean {
                val r=c shr 16 and 255
                val g=c shr 8 and 255
                val b=c and 255
                val v=maxOf(r,g)
                return v>168 && v-b>v*.37 && (g-b)>.5*(r-b) && (r-b)>.8*(g-b)
            }
            val lead=FrameSignals.lead(ratio(404,248,61,52){FrameSignals.light(it)>190},
                ratio(472,261,34,37,::yellow),ratio(575,261,34,37,::yellow),
                ratio(510,267,60,26){maxOf(it shr 16 and 255,it shr 8 and 255,it and 255)<140})
            assertFalse(id,lead)
        }
    }
    @Test fun rejectImpossibleBottom() {
        assertTrue(t.resolveBottom("landlord",hand+listOf("9","6","6"),listOf("BJ","4","4")).isEmpty())
        assertTrue(t.resolveBottom("landlord_up",hand,listOf("BJ","BJ","3")).isEmpty())
    }
    @Test fun mixedClicks() {
        val g=NavigationGate()
        repeat(12) { g.sent("ddz_lobby",it%2==0,it*9000L) }
        assertEquals(6,g.matches)
        g.reset()
        assertEquals(0,g.matches)
        assertEquals(NavigationGate.Action.WAIT,g.observe("ddz_lobby",200000L))
        assertEquals(NavigationGate.Action.WAIT,g.observe(null,201000L))
        assertEquals(NavigationGate.Action.WAIT,g.observe("ddz_lobby",202000L))
    }
    @Test fun roleAndBid() {
        t.updateBids(-1,1)
        t.updateBids(0,2)
        assertArrayEquals(intArrayOf(0,2,-1),t.getPassConstraints("landlord").bids)
        t.reset()
        assertFalse(t.getPassConstraints("landlord_up").hasAny())
    }
}