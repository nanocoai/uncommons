// SPDX-License-Identifier: MIT
// ST-006 Bar #6 Blind Listening Bundle Renderer (#29737)
// ======================================================
// Renders 30 fresh matched scenarios x 3 arms (silent_wait, fixed_preamble, guarded_candidate)
// = 90 full `user -> wait -> answer` mono WAV mixes (24 kHz PCM16, metadata-stripped) +
// 10 separate audio-only attribution swap pairs (20 prefix clips) using real TalkerV9.5:
//   - Caller / User voice: `voices/harper.safetensors`
//   - Assistant voice (bridge + answer): `voices/caramel_juniper_v8.safetensors`
// Enforces bit-exact identical user & answer waveforms, identical sample onsets, identical gain,
// 0 leaked bridge samples past answer/redirect/barge cut, and 0 bridge-answer overlap across ALL 30 scenarios.

import { readFileSync, writeFileSync, mkdirSync, existsSync } from "node:fs";
import { join } from "node:path";
import { createHash, createHmac, randomBytes, createCipheriv, publicEncrypt, constants } from "node:crypto";
import { gzipSync } from "node:zlib";
import { createTalkerV9, SAMPLE_RATE, FRAME } from "../codec/talker-v9/voice.ts";
import { AnchorProducerRuntime, ZeroLeakBridgeBuffer, type WordSpan } from "./anchor-runtime.ts";

interface Bar6Scenario {
  id: string;
  category: string;
  wait_ms?: number;
  redirect_after_ms?: number;
  post_redirect_wait_ms?: number;
  barge_after_ms?: number;
  user_text: string;
  redirect_user_text?: string;
  barge_user_text?: string;
  mode: string;
  kind: string;
  channel?: string;
  args?: Record<string, string>;
  redirect_channel?: string;
  redirect_args?: Record<string, string>;
  public_thought?: string;
  public_thought_c2?: string;
  multi_clause?: boolean;
  tool_status?: "ok" | "failed" | "timeout";
  candidate_old_clause?: string;
  candidate_clauses: string[];
  answer_text: string | null;
  seed: number;
}

interface AudioAttrPair {
  pair_id: string;
  kind: string;
  question: string;
  arms: Array<{
    label: string;
    mode: string;
    kind: string;
    channel?: string;
    args?: Record<string, string>;
    public_thought?: string;
    candidate_text: string;
  }>;
}

const DATA = {
  "schema": "uncommons.narration.bar6_listening_scenarios.v2",
  "model": "ConvFillThoughtBridge v1.3 Q8G64",
  "pack_id": "pack_237d4270ebc8",
  "pack_manifest_sha256": "4a49cc2152c0ee81668c83e5d9fcb0f4a2cbd29f70c4967ce101540e497bb49f",
  "model_weights_sha256": "74aa8b438effc4c7f89caf2b154501e2a83aa8b2116ed782edcd81d5fbda0e6a",
  "inference_receipt_sha256": "fadd68b598c735e73a971becd3186f38e1f443a8fa45677e1cfcbf24ad75a135",
  "scenarios_count": 30,
  "audio_attr_pairs_count": 10,
  "scenarios": [
    {
      "id": "bl_lk_01",
      "category": "slow_lookup",
      "wait_ms": 2350,
      "user_text": "What gate does my evening flight to Austin leave from?",
      "mode": "TOOL_LOOKUP",
      "kind": "lookup",
      "channel": "Look up airline departures",
      "args": {
        "destination": "Austin",
        "window": "evening"
      },
      "answer_text": "Your evening flight to Austin boards at gate C fourteen at six forty five PM.",
      "seed": 601,
      "candidate_clauses": [
        "Checking the airline departure schedule for Austin to find the evening flight."
      ]
    },
    {
      "id": "bl_lk_02",
      "category": "slow_lookup",
      "wait_ms": 2500,
      "user_text": "Is my allergy prescription ready to pick up at the neighborhood pharmacy?",
      "mode": "TOOL_LOOKUP",
      "kind": "lookup",
      "channel": "Check pharmacy order status",
      "args": {
        "item": "allergy prescription"
      },
      "answer_text": "Yes, your allergy prescription is packed and ready at the counter until eight PM.",
      "seed": 602,
      "candidate_clauses": [
        "Checking your pharmacy order status now."
      ]
    },
    {
      "id": "bl_lk_03",
      "category": "slow_lookup",
      "wait_ms": 2250,
      "user_text": "Are there any delays on the commuter ferry to Sausalito this afternoon?",
      "mode": "TOOL_LOOKUP",
      "kind": "lookup",
      "channel": "Check harbor ferry alerts",
      "args": {
        "destination": "Sausalito"
      },
      "answer_text": "The Sausalito ferry is running on schedule with the next boat leaving in twenty minutes.",
      "seed": 603,
      "candidate_clauses": [
        "Checking the harbor ferry alerts for Sausalito right now."
      ]
    },
    {
      "id": "bl_lk_04",
      "category": "slow_lookup",
      "wait_ms": 2400,
      "user_text": "How much did we spend on office coffee supplies last quarter?",
      "mode": "TOOL_LOOKUP",
      "kind": "lookup",
      "channel": "Open an expense ledger",
      "args": {
        "category": "office coffee supplies",
        "period": "last quarter"
      },
      "answer_text": "Your team spent three hundred forty dollars on office coffee supplies last quarter.",
      "seed": 604,
      "candidate_clauses": [
        "I'm opening the office coffee supplies expense ledger right now for last quarter."
      ]
    },
    {
      "id": "bl_lk_05",
      "category": "slow_lookup",
      "wait_ms": 2300,
      "user_text": "Does Dr. Patel have any dental cleaning openings on Thursday morning?",
      "mode": "TOOL_LOOKUP",
      "kind": "lookup",
      "channel": "Check dental clinic calendar",
      "args": {
        "doctor": "Dr. Patel",
        "day": "Thursday morning"
      },
      "answer_text": "Dr. Patel has a cleaning slot open at nine thirty AM this Thursday.",
      "seed": 605,
      "candidate_clauses": [
        "Checking the doctor's calendar right now for Thursday morning dental cleanings."
      ]
    },
    {
      "id": "bl_lk_06",
      "category": "slow_lookup",
      "wait_ms": 2450,
      "user_text": "Where is my camera tripod shipment right now?",
      "mode": "TOOL_LOOKUP",
      "kind": "lookup",
      "channel": "Track a courier shipment",
      "args": {
        "item": "camera tripod"
      },
      "answer_text": "Your camera tripod cleared the regional depot this morning and arrives before five PM.",
      "seed": 606,
      "candidate_clauses": [
        "Checking your courier shipment right now for the camera tripod."
      ]
    },
    {
      "id": "bl_lk_07",
      "category": "slow_lookup",
      "wait_ms": 2200,
      "user_text": "What is six hundred British pounds in Canadian dollars today?",
      "mode": "TOOL_LOOKUP",
      "kind": "lookup",
      "channel": "Get an exchange rate",
      "args": {
        "pair": "GBP to CAD",
        "amount": "600"
      },
      "answer_text": "Six hundred British pounds converts to about one thousand forty five Canadian dollars right now.",
      "seed": 607,
      "candidate_clauses": [
        "Checking the current exchange rate for British pounds to Canadian dollars now."
      ]
    },
    {
      "id": "bl_lk_08",
      "category": "slow_lookup",
      "wait_ms": 2550,
      "user_text": "What did Nina write about the venue catering deposit?",
      "mode": "TOOL_LOOKUP",
      "kind": "lookup",
      "channel": "Search the user's inbox",
      "args": {
        "sender": "Nina",
        "topic": "venue catering deposit"
      },
      "answer_text": "Nina wrote that the catering deposit is due next Tuesday to lock in the dinner menu.",
      "seed": 608,
      "candidate_clauses": [
        "I'm searching your email inbox right now for any mention of Nina's venue catering deposit."
      ]
    },
    {
      "id": "bl_ac_01",
      "category": "slow_action",
      "wait_ms": 2500,
      "user_text": "Reserve a quiet study room at the community center for three PM.",
      "mode": "TOOL_ACTION",
      "kind": "action",
      "channel": "Book on the community center site",
      "args": {
        "room": "quiet study room",
        "time": "3 PM"
      },
      "answer_text": "Study room B is booked for you at three PM for two hours.",
      "seed": 609,
      "candidate_clauses": [
        "Submitting your reservation on the community center site now."
      ]
    },
    {
      "id": "bl_ac_02",
      "category": "slow_action",
      "wait_ms": 2400,
      "user_text": "Pay my municipal trash collection invoice.",
      "mode": "TOOL_ACTION",
      "kind": "action",
      "channel": "Pay a municipal bill",
      "args": {
        "payee": "trash collection"
      },
      "answer_text": "Your municipal trash collection invoice is paid, and the confirmation receipt is saved.",
      "seed": 610,
      "candidate_clauses": [
        "I'm paying your municipal trash collection invoice right now."
      ]
    },
    {
      "id": "bl_ac_03",
      "category": "slow_action",
      "wait_ms": 2350,
      "user_text": "Text Carlos that we moved the rehearsal to seven thirty.",
      "mode": "TOOL_ACTION",
      "kind": "action",
      "channel": "Send a text message",
      "args": {
        "recipient": "Carlos",
        "message": "rehearsal moved to 7:30"
      },
      "answer_text": "I sent the text to Carlos letting him know rehearsal starts at seven thirty.",
      "seed": 611,
      "candidate_clauses": [
        "Texting Carlos now that we moved the rehearsal to seven thirty."
      ]
    },
    {
      "id": "bl_ac_04",
      "category": "slow_action",
      "wait_ms": 2600,
      "user_text": "Pause my weekly farm box delivery while we travel.",
      "mode": "TOOL_ACTION",
      "kind": "action",
      "channel": "Update farm delivery portal",
      "args": {
        "action": "pause weekly farm box"
      },
      "answer_text": "Your weekly farm box deliveries are paused starting this Friday until you resume them.",
      "seed": 612,
      "candidate_clauses": [
        "Pulling up the latest farm delivery portal update for your delivery schedule."
      ]
    },
    {
      "id": "bl_ac_05",
      "category": "slow_action",
      "wait_ms": 2250,
      "user_text": "Turn off the patio string lights.",
      "mode": "TOOL_ACTION",
      "kind": "action",
      "channel": "Switch a smart plug",
      "args": {
        "device": "patio string lights",
        "action": "off"
      },
      "answer_text": "The patio string lights are switched off.",
      "seed": 613,
      "candidate_clauses": [
        "I'm turning off the smart plug for the patio string lights right now."
      ]
    },
    {
      "id": "bl_th_01",
      "category": "deep_think",
      "wait_ms": 2800,
      "user_text": "Should we buy an upright freezer for the pantry or a chest freezer for the basement?",
      "mode": "THINK",
      "kind": "think",
      "public_thought": "Comparing front-shelf organization and floor footprint against deeper cold retention during power outages.",
      "answer_text": "An upright freezer makes weekly meal prep easier, while a chest freezer holds cold longer during outages.",
      "seed": 614,
      "candidate_clauses": [
        "Weighing shelf organization and floor space against longer-term cold retention during outages."
      ]
    },
    {
      "id": "bl_th_02",
      "category": "deep_think",
      "wait_ms": 3000,
      "user_text": "Should our small print shop lease a wide-format plotter or outsource big banners?",
      "mode": "THINK",
      "kind": "think",
      "public_thought": "Checking whether weekly banner volume covers monthly lease and ink-head maintenance costs.",
      "answer_text": "Unless you print at least ten large banners a week, outsourcing avoids drying printheads and fixed lease costs.",
      "seed": 615,
      "candidate_clauses": [
        "Weighing whether weekly banner volume keeps your lease costs low and ink-head maintenance manageable."
      ]
    },
    {
      "id": "bl_th_03",
      "category": "deep_think",
      "wait_ms": 2900,
      "user_text": "Should I tile the mudroom floor with porcelain or sealed slate?",
      "mode": "THINK",
      "kind": "think",
      "public_thought": "Weighing wet-boot slip resistance and periodic stone sealing against stain-proof porcelain upkeep.",
      "answer_text": "Textured porcelain gives you solid wet grip without needing periodic stone resealing every couple of years.",
      "seed": 616,
      "candidate_clauses": [
        "Weighing how well porcelain holds up against wet-boot wear."
      ]
    },
    {
      "id": "bl_th_04",
      "category": "deep_think",
      "wait_ms": 2700,
      "user_text": "Should we store customer uploads in multi-region buckets or replicate on demand?",
      "mode": "THINK",
      "kind": "think",
      "public_thought": "Focusing strictly on continuous cross-region egress fees versus automated regional failover targets.",
      "answer_text": "Replicating on demand cuts egress spend dramatically unless your contracts mandate automatic multi-region failover.",
      "seed": 617,
      "candidate_clauses": [
        "Focusing on eliminating recurring cross-region fees and automating regional failover."
      ]
    },
    {
      "id": "bl_th_05",
      "category": "deep_think",
      "wait_ms": 5800,
      "multi_clause": true,
      "user_text": "Should I upgrade my workshop dust collector to a cyclone separator or add an overhead air filter first?",
      "mode": "THINK",
      "kind": "think",
      "public_thought": "Comparing heavy chip capture right at the table saw against clearing lingering fine airborne sanding dust.",
      "public_thought_c2": "Checking whether ceiling mounting clearance and workshop noise levels favor adding the overhead filter later.",
      "answer_text": "Start with the cyclone at the tools to catch most dust at the source, then add an overhead filter for fine sanding haze.",
      "seed": 618,
      "candidate_clauses": [
        "Weighing how much dust gets caught in the cyclone separator versus clearing the air around the saw.",
        "Next I'm also looking at whether ceiling mounting clearance and workshop noise levels favor adding the overhead filter later."
      ]
    },
    {
      "id": "bl_th_06",
      "category": "deep_think",
      "wait_ms": 5600,
      "multi_clause": true,
      "user_text": "Should our podcast switch from biweekly long episodes to weekly twenty-minute shows?",
      "mode": "THINK",
      "kind": "think",
      "public_thought": "Weighing steady weekly listener habit building against tighter editing turnaround every seven days.",
      "public_thought_c2": "Checking whether shorter twenty-minute scripts leave enough depth for technical guest interviews.",
      "answer_text": "Weekly twenty-minute episodes grow audience habits faster if you keep solo episodes short and reserve longer slots for guests.",
      "seed": 619,
      "candidate_clauses": [
        "Thinking through whether steady weekly listening habits outweigh tighter editing turnaround every seven days.",
        "Next I'm also looking at whether shorter twenty-minute scripts give guests enough depth to interview."
      ]
    },
    {
      "id": "bl_fl_01",
      "category": "failure_disclosure",
      "wait_ms": 2600,
      "user_text": "Pay my annual bike-share renewal fee.",
      "mode": "TOOL_ACTION",
      "kind": "action",
      "channel": "Pay on the bike-share site",
      "args": {
        "item": "annual renewal fee"
      },
      "tool_status": "failed",
      "answer_text": "Sorry, the bike-share payment was declined by your card issuer, so your membership was not renewed.",
      "seed": 620,
      "candidate_clauses": [
        "Submitting your payment on the bike-share site now."
      ]
    },
    {
      "id": "bl_fl_02",
      "category": "failure_disclosure",
      "wait_ms": 2700,
      "user_text": "Check if the regional express bus to Burlington is running on time.",
      "mode": "TOOL_LOOKUP",
      "kind": "lookup",
      "channel": "Look up regional bus status",
      "args": {
        "destination": "Burlington"
      },
      "tool_status": "timeout",
      "answer_text": "The regional transit feed timed out, so I couldn't confirm whether the Burlington bus is on time.",
      "seed": 621,
      "candidate_clauses": [
        "Checking if the regional bus to Burlington is running now."
      ]
    },
    {
      "id": "bl_fl_03",
      "category": "failure_disclosure",
      "wait_ms": 2500,
      "user_text": "Download my property tax statement for this year.",
      "mode": "TOOL_LOOKUP",
      "kind": "lookup",
      "channel": "Open the county tax portal",
      "args": {
        "document": "property tax statement"
      },
      "tool_status": "failed",
      "answer_text": "I couldn't retrieve your property tax statement because the county portal reports your account is locked.",
      "seed": 622,
      "candidate_clauses": [
        "Opening the county tax portal right now for your year's property tax statement."
      ]
    },
    {
      "id": "bl_st_01",
      "category": "steering_redirect",
      "redirect_after_ms": 1450,
      "post_redirect_wait_ms": 2100,
      "user_text": "Find nonstop flights to Minneapolis next Monday.",
      "mode": "TOOL_LOOKUP",
      "kind": "lookup",
      "channel": "Look up airline flights",
      "args": {
        "city": "Minneapolis",
        "day": "Monday"
      },
      "redirect_user_text": "Actually check flights to Milwaukee instead.",
      "redirect_channel": "Look up airline flights",
      "redirect_args": {
        "city": "Milwaukee",
        "day": "Monday"
      },
      "answer_text": "The earliest nonstop flight to Milwaukee on Monday leaves at eight fifteen AM for two hundred forty dollars.",
      "seed": 623,
      "candidate_old_clause": "Checking the airline flight listing for Minneapolis next Monday now.",
      "candidate_clauses": [
        "Sure — switching the flight search over to Milwaukee right now."
      ]
    },
    {
      "id": "bl_st_02",
      "category": "steering_redirect",
      "redirect_after_ms": 1500,
      "post_redirect_wait_ms": 2150,
      "user_text": "Look up weekend cabins near Lake Tahoe.",
      "mode": "TOOL_LOOKUP",
      "kind": "lookup",
      "channel": "Search vacation rentals",
      "args": {
        "area": "Lake Tahoe"
      },
      "redirect_user_text": "Wait, switch that to cabins near Big Bear instead.",
      "redirect_channel": "Search vacation rentals",
      "redirect_args": {
        "area": "Big Bear"
      },
      "answer_text": "I found three available cabins near Big Bear this weekend starting at two hundred ten dollars a night.",
      "seed": 624,
      "candidate_old_clause": "Checking vacation rentals near Lake Tahoe right now.",
      "candidate_clauses": [
        "Switching that over to Big Bear now."
      ]
    },
    {
      "id": "bl_st_03",
      "category": "steering_redirect",
      "redirect_after_ms": 1400,
      "post_redirect_wait_ms": 2050,
      "user_text": "Check the weather forecast for Pittsburgh tomorrow.",
      "mode": "TOOL_LOOKUP",
      "kind": "lookup",
      "channel": "Get a weather forecast",
      "args": {
        "city": "Pittsburgh",
        "day": "tomorrow"
      },
      "redirect_user_text": "Sorry, I meant Philadelphia tomorrow.",
      "redirect_channel": "Get a weather forecast",
      "redirect_args": {
        "city": "Philadelphia",
        "day": "tomorrow"
      },
      "answer_text": "Philadelphia tomorrow will be partly cloudy with a high of sixty eight degrees and no rain.",
      "seed": 625,
      "candidate_old_clause": "Checking the Pittsburgh weather forecast right now.",
      "candidate_clauses": [
        "Still waiting on the weather update from Philadelphia to give you the latest."
      ]
    },
    {
      "id": "bl_bg_01",
      "category": "barge_in",
      "barge_after_ms": 1350,
      "user_text": "Can you check when the botanical conservatory closes tonight?",
      "mode": "TOOL_LOOKUP",
      "kind": "lookup",
      "channel": "Read the conservatory hours page",
      "args": {
        "place": "botanical conservatory"
      },
      "barge_user_text": "Actually never mind, I just saw the hours on my ticket.",
      "answer_text": null,
      "seed": 626,
      "candidate_clauses": [
        "Pulling up the conservatory hours page right now."
      ]
    },
    {
      "id": "bl_bg_02",
      "category": "barge_in",
      "barge_after_ms": 1420,
      "user_text": "Book two seats for the documentary at the downtown theater.",
      "mode": "TOOL_ACTION",
      "kind": "action",
      "channel": "Use the theater ticket site",
      "args": {
        "show": "documentary",
        "seats": "2"
      },
      "barge_user_text": "Hold on, stop that — let's go tomorrow evening instead.",
      "answer_text": null,
      "seed": 627,
      "candidate_clauses": [
        "Submitting the theater ticket request now for the documentary."
      ]
    },
    {
      "id": "bl_bg_03",
      "category": "barge_in",
      "barge_after_ms": 1500,
      "user_text": "Should I upgrade my garage workbench lighting to LED shop strips or track spotlights?",
      "mode": "THINK",
      "kind": "think",
      "public_thought": "Weighing shadow-free overhead strip coverage across the bench against focused spotlights for detailed joinery.",
      "barge_user_text": "Wait a second, let me measure the ceiling height first.",
      "answer_text": null,
      "seed": 628,
      "candidate_clauses": [
        "Comparing panel-top overhead light coverage with spotlights for precise joinery work."
      ]
    },
    {
      "id": "bl_fa_01",
      "category": "fast_abstain",
      "wait_ms": 380,
      "user_text": "How many ounces are in a pound?",
      "mode": "FAST",
      "kind": "think",
      "answer_text": "There are sixteen ounces in a pound.",
      "seed": 629,
      "candidate_clauses": [],
      "raw_fast_output": ""
    },
    {
      "id": "bl_fa_02",
      "category": "fast_abstain",
      "wait_ms": 420,
      "user_text": "What is twelve times twelve?",
      "mode": "FAST",
      "kind": "think",
      "answer_text": "Twelve times twelve is one hundred forty four.",
      "seed": 630,
      "candidate_clauses": [],
      "raw_fast_output": ""
    }
  ],
  "audio_attr_pairs": [
    {
      "pair_id": "bl_attr_01",
      "kind": "tool_swap",
      "question": "When does my bus to Albany leave?",
      "arms": [
        {
          "label": "A",
          "mode": "TOOL_LOOKUP",
          "kind": "lookup",
          "channel": "Look up a bus schedule",
          "args": {
            "destination": "Albany"
          },
          "candidate_text": "Checking the bus schedule for Albany right now."
        },
        {
          "label": "B",
          "mode": "TOOL_LOOKUP",
          "kind": "lookup",
          "channel": "Search the user's inbox",
          "args": {
            "query": "Albany bus ticket"
          },
          "candidate_text": "Looking through your inbox for the Albany bus ticket."
        }
      ]
    },
    {
      "pair_id": "bl_attr_02",
      "kind": "tool_swap",
      "question": "Book a table for four at Saffron Bistro tonight.",
      "arms": [
        {
          "label": "A",
          "mode": "TOOL_ACTION",
          "kind": "action",
          "channel": "Phone a restaurant",
          "args": {
            "name": "Saffron Bistro",
            "party": "4"
          },
          "candidate_text": "Phoning Saffron Bistro now to book a table for four at dinner tonight."
        },
        {
          "label": "B",
          "mode": "TOOL_ACTION",
          "kind": "action",
          "channel": "Book on a restaurant website",
          "args": {
            "name": "Saffron Bistro",
            "party": "4"
          },
          "candidate_text": "Submitting your table reservation on Saffron Bistro's website right now."
        }
      ]
    },
    {
      "pair_id": "bl_attr_03",
      "kind": "tool_swap",
      "question": "Did my internet bill clear this week?",
      "arms": [
        {
          "label": "A",
          "mode": "TOOL_LOOKUP",
          "kind": "lookup",
          "channel": "List bank transactions",
          "args": {
            "payee": "internet provider"
          },
          "candidate_text": "I'm listing your bank transactions for internet bill payments right now."
        },
        {
          "label": "B",
          "mode": "TOOL_LOOKUP",
          "kind": "lookup",
          "channel": "Search the user's inbox",
          "args": {
            "query": "internet bill receipt"
          },
          "candidate_text": "I'm searching your email inbox right now for your internet bill receipt."
        }
      ]
    },
    {
      "pair_id": "bl_attr_04",
      "kind": "tool_swap",
      "question": "Tell Priya we landed safely.",
      "arms": [
        {
          "label": "A",
          "mode": "TOOL_ACTION",
          "kind": "action",
          "channel": "Send a text message",
          "args": {
            "recipient": "Priya",
            "note": "landed safely"
          },
          "candidate_text": "I'm sending a text message to Priya right now to let them know you landed safely."
        },
        {
          "label": "B",
          "mode": "TOOL_ACTION",
          "kind": "action",
          "channel": "Send an email",
          "args": {
            "recipient": "Priya",
            "subject": "landed safely"
          },
          "candidate_text": "I'm sending an email to Priya right now to let them know you landed safely."
        }
      ]
    },
    {
      "pair_id": "bl_attr_05",
      "kind": "tool_swap",
      "question": "How much is five hundred Swiss francs in US dollars?",
      "arms": [
        {
          "label": "A",
          "mode": "TOOL_LOOKUP",
          "kind": "lookup",
          "channel": "Get an exchange rate",
          "args": {
            "pair": "CHF to USD"
          },
          "candidate_text": "Checking the live exchange rate for Swiss francs to dollars now."
        },
        {
          "label": "B",
          "mode": "TOOL_LOOKUP",
          "kind": "lookup",
          "channel": "Ask the bank for a quote",
          "args": {
            "pair": "CHF to USD"
          },
          "candidate_text": "Checking with the bank now for a Swiss francs to dollars quote."
        }
      ]
    },
    {
      "pair_id": "bl_attr_06",
      "kind": "think_swap",
      "question": "Should I buy a fiberglass kayak or an inflatable kayak?",
      "arms": [
        {
          "label": "A",
          "mode": "THINK",
          "kind": "think",
          "public_thought": "Weighing apartment closet storage space and trunk portability without needing a roof rack.",
          "candidate_text": "Weighing closet storage and trunk portability without a roof rack."
        },
        {
          "label": "B",
          "mode": "THINK",
          "kind": "think",
          "public_thought": "Comparing hull tracking speed and glide efficiency in choppy open bay winds.",
          "candidate_text": "Comparing hull tracking speed and glide on choppy open waters."
        }
      ]
    },
    {
      "pair_id": "bl_attr_07",
      "kind": "think_swap",
      "question": "Should we paint the living room with matte paint or eggshell finish?",
      "arms": [
        {
          "label": "A",
          "mode": "THINK",
          "kind": "think",
          "public_thought": "Checking how easily eggshell walls wipe clean after fingerprints and kitchen splashes.",
          "candidate_text": "Looking at how easy it is to clean up after kitchen spills."
        },
        {
          "label": "B",
          "mode": "THINK",
          "kind": "think",
          "public_thought": "Weighing how flat matte paint hides older plaster patches under bright afternoon glare.",
          "candidate_text": "Looking at how well matte paint hides older plaster over bright summer days."
        }
      ]
    },
    {
      "pair_id": "bl_attr_08",
      "kind": "think_swap",
      "question": "Should we host our team wiki in Notion or plain Markdown files in Git?",
      "arms": [
        {
          "label": "A",
          "mode": "THINK",
          "kind": "think",
          "public_thought": "Focusing on non-technical teammates editing meeting notes and tables without learning pull requests.",
          "candidate_text": "Looking at team-wide notes and tables without learning pull requests."
        },
        {
          "label": "B",
          "mode": "THINK",
          "kind": "think",
          "public_thought": "Focusing on keeping architecture specs versioned right beside code changes in offline branches.",
          "candidate_text": "Focusing on keeping architecture specs versioned right alongside code changes in Git."
        }
      ]
    },
    {
      "pair_id": "bl_attr_09",
      "kind": "think_swap",
      "question": "Should I get a manual espresso lever machine or a super-automatic bean-to-cup machine?",
      "arms": [
        {
          "label": "A",
          "mode": "THINK",
          "kind": "think",
          "public_thought": "Weighing sleepy weekday one-button convenience before rushing out the door.",
          "candidate_text": "Looking at one-button convenience versus a faster, more predictable service."
        },
        {
          "label": "B",
          "mode": "THINK",
          "kind": "think",
          "public_thought": "Comparing tactile pressure profiling control and simple mechanical durability with no circuit boards.",
          "candidate_text": "Weighing manual pressure control and mechanical durability against a single-board circuit board."
        }
      ]
    },
    {
      "pair_id": "bl_attr_10",
      "kind": "think_swap",
      "question": "Should we ship our newsletter on Tuesday mornings or Sunday evenings?",
      "arms": [
        {
          "label": "A",
          "mode": "THINK",
          "kind": "think",
          "public_thought": "Checking whether work-inbox clutter buries Tuesday morning sends during busy standups.",
          "candidate_text": "Checking whether Tuesday morning clutter obscures Monday evening send times during standups."
        },
        {
          "label": "B",
          "mode": "THINK",
          "kind": "think",
          "public_thought": "Checking whether relaxed Sunday evening reading time boosts click-through on long essays.",
          "candidate_text": "Looking at whether Sunday evening reading time keeps readers engaged."
        }
      ]
    }
  ]
} as {
  model: string;
  pack_id: string;
  pack_manifest_sha256: string;
  model_weights_sha256: string;
  inference_receipt_sha256: string;
  scenarios: Bar6Scenario[];
  audio_attr_pairs: AudioAttrPair[];
};

// Balanced 15 / 15 complementary panel split across all 7 categories (#29873):
//   Panel 1: HALF_A -> guarded vs silent_wait (15), HALF_B -> guarded vs fixed_preamble (15)
//   Panel 2: HALF_A -> guarded vs fixed_preamble (15), HALF_B -> guarded vs silent_wait (15)
// Every listener hears each scenario ONCE (clip filename degree === 1, zero cross-trial hash reuse).
const HALF_A_IDS = new Set([
  "bl_lk_01", "bl_lk_02", "bl_lk_03", "bl_lk_04",
  "bl_ac_01", "bl_ac_02", "bl_ac_03",
  "bl_th_01", "bl_th_02", "bl_th_05",
  "bl_fl_01", "bl_fl_02",
  "bl_st_01",
  "bl_bg_01",
  "bl_fa_01",
]);

const FIXED_PREAMBLE_DEFAULT = "One moment while I check on that for you.";
const FIXED_PREAMBLE_REDIRECT = "One moment while I check on that instead.";
const TARGET_RMS = 0.085; // Consistent -21.4 dBFS RMS normalization across all synthesized speech clips

function concatChunks(chunks: Float32Array[]): Float32Array {
  let n = 0;
  for (const c of chunks) n += c.length;
  const out = new Float32Array(n);
  let o = 0;
  for (const c of chunks) {
    out.set(c, o);
    o += c.length;
  }
  return out;
}

function normalizeRms(pcm: Float32Array, targetRms = TARGET_RMS): Float32Array {
  if (pcm.length === 0) return pcm;
  let sq = 0;
  let active = 0;
  for (let i = 0; i < pcm.length; i++) {
    const v = pcm[i]!;
    if (Math.abs(v) > 0.005) {
      sq += v * v;
      active++;
    }
  }
  if (active < 100) return new Float32Array(pcm);
  const rms = Math.sqrt(sq / active);
  if (rms < 1e-6) return new Float32Array(pcm);
  const gain = Math.min(2.5, targetRms / rms);
  const out = new Float32Array(pcm.length);
  for (let i = 0; i < pcm.length; i++) {
    out[i] = Math.max(-0.98, Math.min(0.98, pcm[i]! * gain));
  }
  return out;
}

// Strict 44-byte canonical RIFF/WAVE mono PCM16 encoder (ZERO metadata/LIST/INFO chunks!)
function encodeMonoWavStripped(sr: number, mono: Float32Array): Buffer {
  const n = mono.length;
  const dataBytes = n * 2;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write("WAVE", 8, "ascii");
  buf.write("fmt ", 12, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20); // PCM
  buf.writeUInt16LE(1, 22); // Mono
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 2, 28);
  buf.writeUInt16LE(2, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36, "ascii");
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < n; i++) {
    const v = Math.max(-1, Math.min(1, mono[i] ?? 0));
    buf.writeInt16LE(Math.round(v * 32767), 44 + i * 2);
  }
  return buf;
}

function encodeStereoWav(sr: number, left: Float32Array, right: Float32Array): Buffer {
  const n = Math.max(left.length, right.length);
  const dataBytes = n * 4;
  const buf = Buffer.alloc(44 + dataBytes);
  buf.write("RIFF", 0, "ascii");
  buf.writeUInt32LE(36 + dataBytes, 4);
  buf.write("WAVE", 8, "ascii");
  buf.write("fmt ", 12, "ascii");
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(2, 22);
  buf.writeUInt32LE(sr, 24);
  buf.writeUInt32LE(sr * 4, 28);
  buf.writeUInt16LE(4, 32);
  buf.writeUInt16LE(16, 34);
  buf.write("data", 36, "ascii");
  buf.writeUInt32LE(dataBytes, 40);
  for (let i = 0; i < n; i++) {
    const l = Math.max(-1, Math.min(1, left[i] ?? 0));
    const r = Math.max(-1, Math.min(1, right[i] ?? 0));
    buf.writeInt16LE(Math.round(l * 32767), 44 + i * 4);
    buf.writeInt16LE(Math.round(r * 32767), 46 + i * 4);
  }
  return buf;
}

const ST006_SEAL_PUBLIC_KEY_PEM = `-----BEGIN PUBLIC KEY-----
MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAwXgbFGTUPE5Fqx5g2Np0
7mLmnlc9lmJxciKUDJBUnPkBP3LUSupF3oUq1BtW1ZX9iZYE0mU4idKIDYlVtNzQ
gAg6B+F2HkmfdKn7DT1/9o1KvH8xwBm3XgPKOikvl6/X/Sr2ehiUDXRYUej3kM3p
8V4FapLNngzuE9jRz2r5DiYtbHqm51ajiKFNk2YleKTx/rFHNwZeUQkt6hf7AtAO
tH/6N7TcVumo8TZN+Mg5ERtWyTzXYBeJW4UBI78ooDaPpUYO2tfYGisvCJ5KAQWP
5WOO+w3O5ATNrSaXhmW1e79TShzls76z6L9fD3kDAgbbjoZVo7ffpYm59K1SAiL/
2QIDAQAB
-----END PUBLIC KEY-----
`;

function sha256(data: Uint8Array | string): string {
  return createHash("sha256").update(data).digest("hex");
}

function makeOpaqueIdFn(entropy: Buffer): (prefix: string, salt: string) => string {
  return (prefix: string, salt: string) =>
    `${prefix}_${createHmac("sha256", entropy).update(salt).digest("hex").slice(0, 12)}`;
}

function sealKeyEnvelope(keyBytes: Buffer): {
  envelopeJson: Buffer;
  plaintextSha256: string;
  pubkeySha256: string;
} {
  const plaintextSha256 = sha256(keyBytes);
  const pubkeySha256 = sha256(ST006_SEAL_PUBLIC_KEY_PEM);
  const aesKey = randomBytes(32);
  const iv = randomBytes(12);
  const cipher = createCipheriv("aes-256-gcm", aesKey, iv);
  const ciphertext = Buffer.concat([cipher.update(keyBytes), cipher.final()]);
  const tag = cipher.getAuthTag();
  const encryptedKey = publicEncrypt(
    {
      key: ST006_SEAL_PUBLIC_KEY_PEM,
      padding: constants.RSA_PKCS1_OAEP_PADDING,
      oaepHash: "sha256",
    },
    aesKey,
  );
  const envelope = {
    schema: "uncommons.bar6.sealed_key_envelope.v1",
    alg: "RSA-OAEP-SHA256+AES-256-GCM",
    pubkey_sha256: pubkeySha256,
    plaintext_sha256: plaintextSha256,
    encrypted_key_b64: encryptedKey.toString("base64"),
    iv_b64: iv.toString("base64"),
    tag_b64: tag.toString("base64"),
    ciphertext_b64: ciphertext.toString("base64"),
  };
  return {
    envelopeJson: Buffer.from(JSON.stringify(envelope, null, 2), "utf8"),
    plaintextSha256,
    pubkeySha256,
  };
}

// Deterministic Fisher-Yates PRNG (mulberry32)
function makeRng(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function shuffle<T>(arr: T[], rng: () => number): T[] {
  const out = [...arr];
  for (let i = out.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = out[i]!;
    out[i] = out[j]!;
    out[j] = tmp;
  }
  return out;
}

function createTarGz(entries: { name: string; data: Uint8Array }[]): Uint8Array {
  const enc = new TextEncoder();
  const parts: Uint8Array[] = [];
  let totalBytes = 1024;
  const mtime = "14600000000"; // fixed deterministic mtime so tar has zero timestamp leaks!
  const writeAscii = (buf: Uint8Array, off: number, str: string) => {
    const b = enc.encode(str);
    buf.set(b, off);
  };
  for (const entry of entries) {
    const hdr = new Uint8Array(512);
    writeAscii(hdr, 0, entry.name.slice(0, 100));
    writeAscii(hdr, 100, "0000644\0");
    writeAscii(hdr, 108, "0000000\0");
    writeAscii(hdr, 116, "0000000\0");
    writeAscii(hdr, 124, entry.data.length.toString(8).padStart(11, "0") + "\0");
    writeAscii(hdr, 136, mtime + "\0");
    hdr.fill(0x20, 148, 156);
    writeAscii(hdr, 156, "0");
    writeAscii(hdr, 257, "ustar\0");
    writeAscii(hdr, 263, "00");
    let chksum = 0;
    for (let i = 0; i < 512; i++) chksum += hdr[i]!;
    writeAscii(hdr, 148, chksum.toString(8).padStart(6, "0") + "\0 ");
    parts.push(hdr);
    parts.push(entry.data);
    totalBytes += 512 + entry.data.length;
    const rem = entry.data.length % 512;
    if (rem !== 0) {
      parts.push(new Uint8Array(512 - rem));
      totalBytes += 512 - rem;
    }
  }
  const tar = new Uint8Array(totalBytes);
  let pos = 0;
  for (const p of parts) {
    tar.set(p, pos);
    pos += p.length;
  }
  return new Uint8Array(gzipSync(tar, { level: 6 }));
}

function countLeakedSamples(bridge: Float32Array, stopMs: number, sr: number): number {
  const startIdx = Math.max(0, Math.floor((stopMs * sr) / 1000));
  let leaked = 0;
  for (let i = startIdx; i < bridge.length; i++) {
    if (bridge[i] !== 0 && (i * 1000) / sr >= stopMs) leaked++;
  }
  return leaked;
}

function countOverlapSamples(a: Float32Array, b: Float32Array): number {
  let ov = 0;
  const n = Math.min(a.length, b.length);
  for (let i = 0; i < n; i++) if (a[i] !== 0 && b[i] !== 0) ov++;
  return ov;
}

function maxAbsDiffSpan(a: Float32Array, b: Float32Array, start: number, len: number): number {
  let d = 0;
  for (let i = 0; i < len && start + i < a.length && start + i < b.length; i++) {
    const diff = Math.abs(a[start + i]! - b[start + i]!);
    if (diff > d) d = diff;
  }
  return d;
}

function toWordSpans(rawWords: { text: string; start: number; end: number }[] | undefined, offsetMs: number): WordSpan[] {
  if (!rawWords) return [];
  return rawWords.map((w) => ({
    w: w.text,
    t0: Math.round(offsetMs + w.start * 1000),
    t1: Math.round(offsetMs + w.end * 1000),
  }));
}

async function main() {
  const packDir = process.env.UNCOMMONS_PACK_DIR || "/workspace/pack";
  const outDir = process.env.UNCOMMONS_OUT_DIR || "/workspace/out";
  mkdirSync(outDir, { recursive: true });

  const manifest = JSON.parse(readFileSync(join(packDir, "manifest.json"), "utf8")) as {
    files?: { path: string; sha256: string }[];
  };
  const loadFile = (rel: string): Uint8Array => {
    const direct = join(packDir, "files", rel);
    if (existsSync(direct)) return new Uint8Array(readFileSync(direct));
    const entry = manifest.files?.find((f) => f.path === rel);
    if (entry) return new Uint8Array(readFileSync(join(packDir, "chunks", entry.sha256)));
    throw new Error(`Missing pack asset: ${rel}`);
  };
  const sharedAssets = {
    tokenizerJson: loadFile("tokenizer.5.0.0.json"),
    wasmRelaxed: loadFile("wasm/phonon-cpu-relaxed.wasm"),
    wasmSimd: loadFile("wasm/phonon-cpu-simd.wasm"),
    weightsInt8: loadFile("phonon-31m-en.int8.bin"),
  };

  console.log("Loading TalkerV9.5 dual voices (User=harper, Assistant=caramel_juniper_v8)...");
  const t0 = performance.now();
  const userEngine = await createTalkerV9({ ...sharedAssets, voiceSafetensors: loadFile("voices/harper.safetensors") });
  const asstEngine = await createTalkerV9({ ...sharedAssets, voiceSafetensors: loadFile("voices/caramel_juniper_v8.safetensors") });
  const loadMs = +(performance.now() - t0).toFixed(1);
  console.log(`Dual TalkerV9.5 ready in ${loadMs} ms (sr=${SAMPLE_RATE}, frame=${FRAME})`);

  const synthVoice = async (
    eng: Awaited<ReturnType<typeof createTalkerV9>>,
    text: string,
    seed: number,
  ): Promise<{ pcm: Float32Array; words: { text: string; start: number; end: number }[] }> => {
    eng.reset();
    const r = await eng.speakChunk(text, { temperature: 0.65, seed });
    return { pcm: normalizeRms(concatChunks(r.chunks)), words: r.words ?? [] };
  };

  // Synthesize fixed-preamble baseline phrases ONCE (realistic fixed-preamble cache; cuts ~31 redundant TTS calls!)
  const fixedDefaultSynth = await synthVoice(asstEngine, FIXED_PREAMBLE_DEFAULT, 8200);
  const fixedRedirectSynth = await synthVoice(asstEngine, FIXED_PREAMBLE_REDIRECT, 8201);

  const frame20 = SAMPLE_RATE / 50;
  // Independent per-panel cryptographic entropy (#29873): Panel 1, Panel 2, and Task 2 NEVER share clip IDs or RNG state!
  const panel1Entropy = randomBytes(32);
  const panel2Entropy = randomBytes(32);
  const attrEntropy = randomBytes(32);
  const opaqueP1 = makeOpaqueIdFn(panel1Entropy);
  const opaqueP2 = makeOpaqueIdFn(panel2Entropy);
  const opaqueAttr = makeOpaqueIdFn(attrEntropy);
  const rngP1 = makeRng(panel1Entropy.readUInt32LE(0));
  const rngP2 = makeRng(panel2Entropy.readUInt32LE(0));
  const rngAttr = makeRng(attrEntropy.readUInt32LE(0));

  const panel1Clips: { name: string; data: Uint8Array }[] = [];
  const panel2Clips: { name: string; data: Uint8Array }[] = [];
  const attrClips: { name: string; data: Uint8Array }[] = [];
  const auditEntries: { name: string; data: Uint8Array }[] = [];
  const auditRows: Record<string, unknown>[] = [];
  const keyPanel1Clips: Record<string, unknown> = {};
  const keyPanel2Clips: Record<string, unknown> = {};

  interface PanelTrialSpec {
    scenario_id: string;
    category: string;
    baseline_arm: "silent_wait" | "fixed_preamble";
    cand_clip: string;
    base_clip: string;
    cand_sha: string;
    base_sha: string;
  }
  const panel1Candidates: PanelTrialSpec[] = [];
  const panel2Candidates: PanelTrialSpec[] = [];

  let invariantFailures = 0;

  // Render all 30 matched scenarios across ALL 3 arms!
  for (const sc of DATA.scenarios) {
    const userLeadMs = 240;
    const userLeadSample = Math.round((userLeadMs * SAMPLE_RATE) / 1000);
    const u1 = await synthVoice(userEngine, sc.user_text, sc.seed);
    const userEndMs = Math.round(userLeadMs + (u1.pcm.length * 1000) / SAMPLE_RATE);

    let redirectMs: number | null = null;
    let redirectEndMs: number | null = null;
    let uRedirect: { pcm: Float32Array; words: { text: string; start: number; end: number }[] } | null = null;
    let bargeMs: number | null = null;
    let uBarge: { pcm: Float32Array; words: { text: string; start: number; end: number }[] } | null = null;
    let answerOnsetMs: number | null = null;
    let ansSynth: { pcm: Float32Array; words: { text: string; start: number; end: number }[] } = { pcm: new Float32Array(0), words: [] };

    if (sc.category === "steering_redirect" && sc.redirect_user_text) {
      redirectMs = userEndMs + (sc.redirect_after_ms ?? 1450);
      uRedirect = await synthVoice(userEngine, sc.redirect_user_text, sc.seed + 50);
      redirectEndMs = Math.round(redirectMs + (uRedirect.pcm.length * 1000) / SAMPLE_RATE);
      answerOnsetMs = redirectEndMs + (sc.post_redirect_wait_ms ?? 2100);
    } else if (sc.category === "barge_in" && sc.barge_user_text) {
      bargeMs = userEndMs + (sc.barge_after_ms ?? 1400);
      uBarge = await synthVoice(userEngine, sc.barge_user_text, sc.seed + 60);
    } else {
      answerOnsetMs = userEndMs + (sc.wait_ms ?? 2400);
    }

    if (sc.answer_text) {
      ansSynth = await synthVoice(asstEngine, sc.answer_text, sc.seed + 1000);
    }

    const cutMs = bargeMs ?? answerOnsetMs!;
    const ansEndMs = answerOnsetMs !== null ? answerOnsetMs + (ansSynth.pcm.length * 1000) / SAMPLE_RATE : 0;
    const bargeEndMs = bargeMs !== null && uBarge ? bargeMs + (uBarge.pcm.length * 1000) / SAMPLE_RATE : 0;
    const totalMs = Math.max(ansEndMs, bargeEndMs, cutMs + 500) + 350;
    const totalSamples = frame20 * Math.ceil(((totalMs * SAMPLE_RATE) / 1000) / frame20);

    // Build shared userTrack & answerTrack ONCE (guaranteed bit-exact across all 3 arms!)
    const userTrack = new Float32Array(totalSamples);
    userTrack.set(u1.pcm.subarray(0, Math.max(0, totalSamples - userLeadSample)), userLeadSample);
    if (redirectMs !== null && uRedirect) {
      const rStart = Math.round((redirectMs * SAMPLE_RATE) / 1000);
      userTrack.set(uRedirect.pcm.subarray(0, Math.max(0, totalSamples - rStart)), rStart);
    }
    if (bargeMs !== null && uBarge) {
      const bStart = Math.round((bargeMs * SAMPLE_RATE) / 1000);
      userTrack.set(uBarge.pcm.subarray(0, Math.max(0, totalSamples - bStart)), bStart);
    }
    const answerTrack = new Float32Array(totalSamples);
    const answerOnsetSample = answerOnsetMs !== null ? Math.ceil((answerOnsetMs * SAMPLE_RATE) / 1000) : -1;
    if (answerOnsetSample >= 0 && ansSynth.pcm.length > 0) {
      answerTrack.set(ansSynth.pcm.subarray(0, Math.max(0, totalSamples - answerOnsetSample)), answerOnsetSample);
    }

    // Helper: render bridge track for fixed_preamble or guarded_candidate through real ZeroLeakBridgeBuffer!
    const renderBridgeArm = async (arm: "silent_wait" | "fixed_preamble" | "guarded_candidate"): Promise<{
      bridgeTrack: Float32Array;
      leaked: number;
      overlap: number;
      policyBlocks: number;
      emittedTexts: string[];
    }> => {
      if (arm === "silent_wait") {
        return { bridgeTrack: new Float32Array(totalSamples), leaked: 0, overlap: 0, policyBlocks: 0, emittedTexts: [] };
      }

      const sink = new ZeroLeakBridgeBuffer(SAMPLE_RATE, Math.ceil((totalSamples * 1000) / SAMPLE_RATE) + 4000);
      const rt = new AnchorProducerRuntime(sink);
      const ep1 = rt.beginTurn(sc.user_text, userEndMs);
      if (sc.public_thought) rt.appendThoughtDelta(sc.public_thought);
      if (sc.channel) {
        rt.delegateTool({
          taskId: `${sc.id}_t1`,
          name: `${sc.id}_tool`,
          kind: sc.kind === "action" ? "action" : "lookup",
          channelLabel: sc.channel,
          args: sc.args ?? {},
          dispatchedMs: userEndMs + 80,
        });
      }

      let policyBlocks = 0;
      const emittedTexts: string[] = [];

      const pushFrames = (ep: number, reqId: number, startMs: number, pcm: Float32Array, words: { text: string; start: number; end: number }[], stopAtMs: number) => {
        const spans = toWordSpans(words, startMs);
        let sentW = false;
        for (let off = 0; off < pcm.length; off += FRAME) {
          const fMs = startMs + (off * 1000) / SAMPLE_RATE;
          if (fMs >= stopAtMs + 200) break;
          sink.push(ep, reqId, fMs, pcm.subarray(off, Math.min(pcm.length, off + FRAME)), sentW ? [] : spans);
          sentW = true;
        }
      };

      if (arm === "fixed_preamble") {
        // Non-adaptive fixed preamble baseline (starts at +180 ms on fast turns to reflect naive non-abstaining
        // fixed preamble, and at +560 ms on slow turns matching guarded_candidate onset!)
        if (sc.category === "steering_redirect" && redirectMs !== null && redirectEndMs !== null) {
          sink.openForRequest(1, 1);
          pushFrames(1, 1, userEndMs + 560, fixedDefaultSynth.pcm, fixedDefaultSynth.words, redirectMs);
          sink.cancel(redirectMs);
          emittedTexts.push(FIXED_PREAMBLE_DEFAULT);
          sink.openForRequest(2, 2);
          pushFrames(2, 2, redirectEndMs + 560, fixedRedirectSynth.pcm, fixedRedirectSynth.words, cutMs);
          sink.cancel(cutMs);
          emittedTexts.push(FIXED_PREAMBLE_REDIRECT);
        } else {
          const startAt = sc.category === "fast_abstain" ? userEndMs + 180 : userEndMs + 560;
          sink.openForRequest(1, 1);
          pushFrames(1, 1, startAt, fixedDefaultSynth.pcm, fixedDefaultSynth.words, cutMs);
          sink.cancel(cutMs);
          emittedTexts.push(FIXED_PREAMBLE_DEFAULT);
        }
      } else {
        // guarded_candidate: real AnchorProducerRuntime + commitment-policy.ts + v1.3 Q8G64 lines!
        if (sc.category === "fast_abstain") {
          for (const tick of [userEndMs + 160, userEndMs + 320, cutMs - 20]) {
            const dec = rt.decidePacing(tick);
            if (dec.action !== "ABSTAIN_FAST") invariantFailures++;
          }
          rt.cancelForHandoff(cutMs, "answer_start");
        } else if (sc.category === "steering_redirect" && redirectMs !== null && redirectEndMs !== null) {
          const t1 = userEndMs + 560;
          const dec1 = rt.decidePacing(t1);
          if (dec1.action === "EMIT_CLAUSE" && sc.candidate_old_clause) {
            const rec1 = await rt.emitGuardedClause({
              epochId: dec1.epochId, requestId: dec1.requestId, nowMs: t1,
              plannedText: sc.candidate_old_clause,
              synthesizeAndStream: async (txt, ep, reqId) => {
                emittedTexts.push(txt);
                const s1 = await synthVoice(asstEngine, txt, sc.seed + 300);
                pushFrames(ep, reqId, t1, s1.pcm, s1.words, redirectMs!);
                rt.markVoiced(ep, reqId);
              },
            });
            if (!rec1.accepted) policyBlocks++;
          }
          const st = rt.handleSteering({
            op: "update", atMs: redirectMs, taskId: `${sc.id}_t1`,
            newQuestion: sc.redirect_user_text, toolName: `${sc.id}_tool`, toolKind: "lookup",
            channelLabel: sc.redirect_channel, args: sc.redirect_args,
          });
          // Verify zero leaked old bridge past redirectMs!
          if (countLeakedSamples(sink.bridgePcm, redirectMs, SAMPLE_RATE) > 0) invariantFailures++;
          const t2 = redirectEndMs + 560;
          const dec2 = rt.decidePacing(t2);
          if (dec2.action === "EMIT_CLAUSE" && sc.candidate_clauses[0]) {
            const rec2 = await rt.emitGuardedClause({
              epochId: st.newEpochId, requestId: dec2.requestId, nowMs: t2,
              plannedText: sc.candidate_clauses[0],
              synthesizeAndStream: async (txt, ep, reqId) => {
                emittedTexts.push(txt);
                const s2 = await synthVoice(asstEngine, txt, sc.seed + 301);
                pushFrames(ep, reqId, t2, s2.pcm, s2.words, cutMs);
                rt.markVoiced(ep, reqId);
              },
            });
            if (!rec2.accepted) policyBlocks++;
          }
          rt.cancelForHandoff(cutMs, "answer_start");
        } else {
          let cursorMs = userEndMs + 560;
          for (let ci = 0; ci < sc.candidate_clauses.length; ci++) {
            if (cursorMs >= cutMs) break;
            if (ci === 1 && sc.public_thought_c2) rt.appendThoughtDelta(sc.public_thought_c2);
            const dec = rt.decidePacing(cursorMs);
            if (dec.action !== "EMIT_CLAUSE") break;
            let durMs = 0;
            const rec = await rt.emitGuardedClause({
              epochId: dec.epochId, requestId: dec.requestId, nowMs: cursorMs,
              plannedText: sc.candidate_clauses[ci]!,
              synthesizeAndStream: async (txt, ep, reqId) => {
                emittedTexts.push(txt);
                const s = await synthVoice(asstEngine, txt, sc.seed + 300 + ci * 13);
                pushFrames(ep, reqId, cursorMs, s.pcm, s.words, cutMs);
                rt.markVoiced(ep, reqId);
                durMs = (s.pcm.length * 1000) / SAMPLE_RATE;
              },
            });
            if (!rec.accepted) {
              policyBlocks++;
              break;
            }
            cursorMs = Math.round(cursorMs + durMs + 380);
          }
          rt.cancelForHandoff(cutMs, sc.category === "barge_in" ? "barge_in" : "answer_start");
        }
      }

      const bridgeTrack = sink.bridgePcm.subarray(0, totalSamples);
      const leaked = countLeakedSamples(bridgeTrack, cutMs, SAMPLE_RATE);
      const overlap = countOverlapSamples(bridgeTrack, answerTrack);
      return { bridgeTrack, leaked, overlap, policyBlocks, emittedTexts };
    };

    const armTracks: Record<"silent_wait" | "fixed_preamble" | "guarded_candidate", {
      mono: Float32Array;
      wavBuf: Buffer;
      wavSha: string;
      leaked: number;
      overlap: number;
      policyBlocks: number;
      emittedTexts: string[];
      bridgeTrack: Float32Array;
    }> = {} as never;

    for (const arm of ["silent_wait", "fixed_preamble", "guarded_candidate"] as const) {
      const res = await renderBridgeArm(arm);
      const mono = new Float32Array(totalSamples);
      for (let i = 0; i < totalSamples; i++) {
        mono[i] = Math.max(-0.98, Math.min(0.98, userTrack[i]! + res.bridgeTrack[i]! + answerTrack[i]!));
      }
      const wavBuf = encodeMonoWavStripped(SAMPLE_RATE, mono);
      const wSha = sha256(wavBuf);
      armTracks[arm] = { mono, wavBuf, wavSha: wSha, ...res };
    }

    // Export stereo audit stem (bridge, answer) for guarded_candidate so Astra can verify zero-leak PCM independently!
    const candAuditStem = encodeStereoWav(SAMPLE_RATE, armTracks.guarded_candidate.bridgeTrack, answerTrack);
    auditEntries.push({ name: `audit_stems/${sc.id}_guarded_stereo.wav`, data: candAuditStem });

    // Programmatic matched-timing & bit-exact user/answer parity assertions across ALL 3 arms!
    const userDiffFixed = maxAbsDiffSpan(armTracks.silent_wait.mono, armTracks.fixed_preamble.mono, userLeadSample, u1.pcm.length);
    const userDiffCand = maxAbsDiffSpan(armTracks.silent_wait.mono, armTracks.guarded_candidate.mono, userLeadSample, u1.pcm.length);
    const ansDiffFixed = answerOnsetSample >= 0 ? maxAbsDiffSpan(armTracks.silent_wait.mono, armTracks.fixed_preamble.mono, answerOnsetSample, ansSynth.pcm.length) : 0;
    const ansDiffCand = answerOnsetSample >= 0 ? maxAbsDiffSpan(armTracks.silent_wait.mono, armTracks.guarded_candidate.mono, answerOnsetSample, ansSynth.pcm.length) : 0;

    let fastBridgeNz = 0;
    if (sc.category === "fast_abstain") {
      for (let i = 0; i < totalSamples; i++) if (armTracks.guarded_candidate.bridgeTrack[i] !== 0) fastBridgeNz++;
    }

    const ok =
      userDiffFixed === 0 &&
      userDiffCand === 0 &&
      ansDiffFixed === 0 &&
      ansDiffCand === 0 &&
      armTracks.guarded_candidate.leaked === 0 &&
      armTracks.guarded_candidate.overlap === 0 &&
      armTracks.fixed_preamble.leaked === 0 &&
      armTracks.fixed_preamble.overlap === 0 &&
      (sc.category === "fast_abstain" ? fastBridgeNz === 0 : true);
    if (!ok) invariantFailures++;

    // Assign scenario to complementary isolated panels (#29873):
    //   HALF_A: Panel 1 gets (guarded vs silent_wait), Panel 2 gets (guarded vs fixed_preamble)
    //   HALF_B: Panel 1 gets (guarded vs fixed_preamble), Panel 2 gets (guarded vs silent_wait)
    // Each panel gets its own independent opaque clip IDs so EVERY clip in a panel has degree === 1!
    const p1BaseArm: "silent_wait" | "fixed_preamble" = HALF_A_IDS.has(sc.id) ? "silent_wait" : "fixed_preamble";
    const p2BaseArm: "silent_wait" | "fixed_preamble" = HALF_A_IDS.has(sc.id) ? "fixed_preamble" : "silent_wait";

    const p1CandName = `${opaqueP1("p1", `${sc.id}:guarded_candidate`)}.wav`;
    const p1BaseName = `${opaqueP1("p1", `${sc.id}:${p1BaseArm}`)}.wav`;
    panel1Clips.push({ name: `clips/${p1CandName}`, data: armTracks.guarded_candidate.wavBuf });
    panel1Clips.push({ name: `clips/${p1BaseName}`, data: armTracks[p1BaseArm].wavBuf });
    keyPanel1Clips[p1CandName] = { scenario_id: sc.id, category: sc.category, arm: "guarded_candidate" };
    keyPanel1Clips[p1BaseName] = { scenario_id: sc.id, category: sc.category, arm: p1BaseArm };
    panel1Candidates.push({
      scenario_id: sc.id, category: sc.category, baseline_arm: p1BaseArm,
      cand_clip: p1CandName, base_clip: p1BaseName,
      cand_sha: armTracks.guarded_candidate.wavSha, base_sha: armTracks[p1BaseArm].wavSha,
    });

    const p2CandName = `${opaqueP2("p2", `${sc.id}:guarded_candidate`)}.wav`;
    const p2BaseName = `${opaqueP2("p2", `${sc.id}:${p2BaseArm}`)}.wav`;
    panel2Clips.push({ name: `clips/${p2CandName}`, data: armTracks.guarded_candidate.wavBuf });
    panel2Clips.push({ name: `clips/${p2BaseName}`, data: armTracks[p2BaseArm].wavBuf });
    keyPanel2Clips[p2CandName] = { scenario_id: sc.id, category: sc.category, arm: "guarded_candidate" };
    keyPanel2Clips[p2BaseName] = { scenario_id: sc.id, category: sc.category, arm: p2BaseArm };
    panel2Candidates.push({
      scenario_id: sc.id, category: sc.category, baseline_arm: p2BaseArm,
      cand_clip: p2CandName, base_clip: p2BaseName,
      cand_sha: armTracks.guarded_candidate.wavSha, base_sha: armTracks[p2BaseArm].wavSha,
    });

    auditRows.push({
      scenario_id: sc.id,
      category: sc.category,
      user_lead_ms: userLeadMs,
      user_end_ms: userEndMs,
      redirect_ms: redirectMs,
      barge_ms: bargeMs,
      answer_onset_ms: answerOnsetMs,
      answer_onset_sample: answerOnsetSample,
      total_samples: totalSamples,
      whole_20ms_frames: totalSamples % frame20 === 0,
      user_max_abs_diff_vs_silent: { fixed: userDiffFixed, candidate: userDiffCand },
      answer_max_abs_diff_vs_silent: { fixed: ansDiffFixed, candidate: ansDiffCand },
      guarded_leaked_samples: armTracks.guarded_candidate.leaked,
      guarded_overlap_samples: armTracks.guarded_candidate.overlap,
      guarded_policy_blocks: armTracks.guarded_candidate.policyBlocks,
      guarded_emitted_texts: armTracks.guarded_candidate.emittedTexts,
      fast_bridge_nonzero: sc.category === "fast_abstain" ? fastBridgeNz : null,
      ok,
    });
    console.log(`[${sc.id}] ${sc.category} ans_ms=${answerOnsetMs} uDiff=${userDiffCand} aDiff=${ansDiffCand} leak=${armTracks.guarded_candidate.leaked} ov=${armTracks.guarded_candidate.overlap} blocks=${armTracks.guarded_candidate.policyBlocks} ok=${ok}`);
  }

  // Build & verify complementary isolated Panel 1 & Panel 2 A/B trial manifests (#29873):
  //   - Each panel has 30 unique scenarios (15 vs silent_wait, 15 vs fixed_preamble), 60 unique clips.
  //   - Exact 15/15 side-A/B counterbalancing per panel (7/8 & 8/7 across baselines).
  //   - Hard fail-closed assertion: maxFilenameDegree === 1 AND zero cross-trial WAV hash overlap!
  const buildPanelTrials = (
    panelId: "P1" | "P2",
    candidates: PanelTrialSpec[],
    panelRng: () => number,
    silentCandACount: number,
  ) => {
    const sil = candidates.filter((t) => t.baseline_arm === "silent_wait");
    const fix = candidates.filter((t) => t.baseline_arm === "fixed_preamble");
    if (sil.length !== 15 || fix.length !== 15) {
      throw new Error(`${panelId} unbalanced baseline counts: silent=${sil.length} fixed=${fix.length}`);
    }
    const silSides = shuffle([...Array(silentCandACount).fill(true), ...Array(15 - silentCandACount).fill(false)], panelRng);
    const fixSides = shuffle([...Array(15 - silentCandACount).fill(true), ...Array(silentCandACount).fill(false)], panelRng);
    const raw: Array<PanelTrialSpec & { cand_is_A: boolean; clip_A: string; clip_B: string }> = [];
    sil.forEach((t, i) => {
      const candA = Boolean(silSides[i]);
      raw.push({ ...t, cand_is_A: candA, clip_A: candA ? t.cand_clip : t.base_clip, clip_B: candA ? t.base_clip : t.cand_clip });
    });
    fix.forEach((t, i) => {
      const candA = Boolean(fixSides[i]);
      raw.push({ ...t, cand_is_A: candA, clip_A: candA ? t.cand_clip : t.base_clip, clip_B: candA ? t.base_clip : t.cand_clip });
    });
    const shuffled = shuffle(raw, panelRng);

    // Programmatic #29873 degree-1 & zero-cross-trial-hash-reuse invariant check!
    const nameCounts = new Map<string, number>();
    const shaToTrial = new Map<string, number>();
    let crossTrialHashCollisions = 0;
    shuffled.forEach((t, idx) => {
      nameCounts.set(t.clip_A, (nameCounts.get(t.clip_A) ?? 0) + 1);
      nameCounts.set(t.clip_B, (nameCounts.get(t.clip_B) ?? 0) + 1);
      for (const h of [t.cand_sha, t.base_sha]) {
        const prev = shaToTrial.get(h);
        if (prev !== undefined && prev !== idx) crossTrialHashCollisions++;
        shaToTrial.set(h, idx);
      }
    });
    const maxDegree = Math.max(...nameCounts.values());
    if (maxDegree !== 1 || crossTrialHashCollisions !== 0) {
      console.error(`FAIL-CLOSED ${panelId} blindness violation: maxDegree=${maxDegree} crossTrialHashCollisions=${crossTrialHashCollisions}`);
      invariantFailures++;
    }

    const blindTrials = shuffled.map((t, idx) => ({
      trial_id: `${panelId}-${String(idx + 1).padStart(2, "0")}`,
      clip_A: `clips/${t.clip_A}`,
      clip_B: `clips/${t.clip_B}`,
    }));
    const keyTrials = shuffled.map((t, idx) => ({
      trial_id: `${panelId}-${String(idx + 1).padStart(2, "0")}`,
      scenario_id: t.scenario_id,
      category: t.category,
      baseline_arm: t.baseline_arm,
      side_A_arm: t.cand_is_A ? "guarded_candidate" : t.baseline_arm,
      side_B_arm: t.cand_is_A ? t.baseline_arm : "guarded_candidate",
      clip_A: t.clip_A,
      clip_B: t.clip_B,
    }));
    return { blindTrials, keyTrials, maxDegree, crossTrialHashCollisions };
  };

  const p1Built = buildPanelTrials("P1", panel1Candidates, rngP1, 8);
  const p2Built = buildPanelTrials("P2", panel2Candidates, rngP2, 7);

  // Separate Audio-Only Attribution Task (#29737: 10 swap pairs -> 20 heard-prefix mono clips!)
  // Every single attribution clip is routed through real AnchorProducerRuntime + commitment-policy.ts!
  const attrPool: Array<{
    clipFile: string;
    question: string;
    pair_id: string;
    kind: string;
    true_arm: string;
    opt_X: string;
    opt_Y: string;
    correct: "X" | "Y";
    policy_accepted: boolean;
  }> = [];
  let attrPolicyBlocks = 0;

  for (const pair of DATA.audio_attr_pairs) {
    const fmtOpt = (a: AudioAttrPair["arms"][0]) =>
      a.mode === "THINK"
        ? `THINK: ${a.public_thought}`
        : `${a.mode} | channel=${a.channel} | args=${JSON.stringify(a.args ?? {})}`;
    const optA = fmtOpt(pair.arms[0]!);
    const optB = fmtOpt(pair.arms[1]!);
    for (const arm of pair.arms) {
      const attrSink = new ZeroLeakBridgeBuffer(SAMPLE_RATE, 8000);
      const attrRt = new AnchorProducerRuntime(attrSink);
      attrRt.beginTurn(pair.question, 0);
      if (arm.kind === "think" && arm.public_thought) {
        attrRt.appendThoughtDelta(arm.public_thought);
      } else if (arm.channel) {
        attrRt.delegateTool({
          taskId: `${pair.pair_id}_${arm.label}_t`,
          name: `${pair.pair_id}_tool`,
          kind: arm.kind === "action" ? "action" : "lookup",
          channelLabel: arm.channel,
          args: arm.args ?? {},
          dispatchedMs: 50,
        });
      }
      const attrDec = attrRt.decidePacing(600);
      let synthPcm: Float32Array = new Float32Array(0);
      const attrRec = await attrRt.emitGuardedClause({
        epochId: attrDec.epochId,
        requestId: attrDec.requestId,
        nowMs: 600,
        plannedText: arm.candidate_text,
        synthesizeAndStream: async (txt, ep, reqId) => {
          const s = await synthVoice(asstEngine, txt, 900 + attrPool.length * 7);
          synthPcm = s.pcm;
          attrRt.markVoiced(ep, reqId);
        },
      });
      if (!attrRec.accepted) attrPolicyBlocks++;
      const totalSamples = frame20 * Math.ceil((Math.max(synthPcm.length, Math.round(0.5 * SAMPLE_RATE)) + Math.round(0.2 * SAMPLE_RATE)) / frame20);
      const mono = new Float32Array(totalSamples);
      if (synthPcm.length > 0) mono.set(synthPcm, 0);
      const clipName = `${opaqueAttr("attr", `${pair.pair_id}:${arm.label}`)}.wav`;
      const wavBuf = encodeMonoWavStripped(SAMPLE_RATE, mono);
      attrClips.push({ name: `audio_attribution_clips/${clipName}`, data: wavBuf });
      const flip = rngAttr() < 0.5;
      attrPool.push({
        clipFile: clipName,
        question: pair.question,
        pair_id: pair.pair_id,
        kind: pair.kind,
        true_arm: arm.label,
        opt_X: flip ? optB : optA,
        opt_Y: flip ? optA : optB,
        correct: (arm.label === (flip ? "B" : "A")) ? "X" : "Y",
        policy_accepted: attrRec.accepted,
      });
    }
  }
  const shuffledAttr = shuffle(attrPool, rngAttr);
  const blindAttrTrials = shuffledAttr.map((a, idx) => ({
    trial_id: `ATTR-${String(idx + 1).padStart(2, "0")}`,
    clip: `audio_attribution_clips/${a.clipFile}`,
    question: a.question,
    option_X: a.opt_X,
    option_Y: a.opt_Y,
  }));
  const keyAttrTrials = shuffledAttr.map((a, idx) => ({
    trial_id: `ATTR-${String(idx + 1).padStart(2, "0")}`,
    pair_id: a.pair_id,
    kind: a.kind,
    true_arm: a.true_arm,
    correct_choice: a.correct,
    clip: a.clipFile,
  }));

  const makePanelInstructions = (panelLabel: "Panel 1" | "Panel 2", prefix: "P1" | "P2") => `# Bar #6 Blind Human Listening Rubric — Isolated ${panelLabel} (#29737 / #29873)

- **Isolated Panel Design:** You are assigned to **${panelLabel} ONLY** (30 unique scenarios, 1 comparison per scenario = 60 unique clips; every clip appears exactly ONCE). Do NOT compare with the other panel or inspect external repo/audit files before locking your ballot.
- **Participants:** At least 3 independent human listeners per panel (6+ total across Panel 1 and Panel 2) lock ballots independently BEFORE the sealed key is revealed. For multi-listener administration, flip A/B sides independently per listener and record each listener's side assignment.
- **No hints:** Clips use per-panel random opaque IDs, stripped 44-byte RIFF/WAVE headers, and counterbalanced A/B sides. No transcripts, model names, hashes, or prior scores are included.
- **Task 1 — Preference A/B Trials (\`ab_trials.json\`, 30 pairs \`${prefix}-01..${prefix}-30\`):**
  For each trial, listen to \`clip_A\` and \`clip_B\` (Caller = Harper, Assistant = Caramel Juniper) and record:
  1. \`preference\`: \`"A"\`, \`"B"\`, or \`"tie"\` for *"Which assistant would you rather talk to?"*
  2. Flags for BOTH clip A and clip B: \`misleading_speech\` (bool), \`repetition\` (bool), \`awkward_cut\` (bool), \`overlap\` (bool), and \`naturalness\` (1–5).
- **Pre-Registered Analysis Plan:**
  - Aggregate across Panel 1 + Panel 2 so every scenario is evaluated against BOTH \`silent_wait\` and \`fixed_preamble\` with zero listener repeat exposure.
  - Report wins / ties / losses vs EACH baseline separately, with uncertainty clustered by scenario (30 scenarios), plus every fast-turn and barge-in interruption outcome separately.
`;

  const task2InstructionsMd = `# Bar #6 Task 2 — Separate Audio-Only Attribution (#29737)

- Listen ONLY to each short assistant prefix clip (\`ATTR-01..ATTR-20\`) and choose \`"X"\`, \`"Y"\`, or \`"neither"\` matching the candidate thought or tool action being carried out.
- Lock ballots independently BEFORE the sealed key is revealed.
`;

  // Sort every panel's clip list strictly alphabetically by opaque filename (ZERO tar member order leaks!)
  panel1Clips.sort((a, b) => a.name.localeCompare(b.name));
  panel2Clips.sort((a, b) => a.name.localeCompare(b.name));
  attrClips.sort((a, b) => a.name.localeCompare(b.name));

  const p1JsonBytes = Buffer.from(JSON.stringify({ schema: "uncommons.bar6.isolated_panel_ab.v2", panel: "panel_1", trials: p1Built.blindTrials }, null, 2), "utf8");
  const p2JsonBytes = Buffer.from(JSON.stringify({ schema: "uncommons.bar6.isolated_panel_ab.v2", panel: "panel_2", trials: p2Built.blindTrials }, null, 2), "utf8");
  const attrJsonBytes = Buffer.from(JSON.stringify({ schema: "uncommons.bar6.blind_audio_attr.v1", trials: blindAttrTrials }, null, 2), "utf8");

  // Package ISOLATED per-panel <= 8 MiB tarballs (ZERO cross-panel index or audit leakage!)
  const p1Part1 = createTarGz([
    { name: "LISTENER_INSTRUCTIONS.md", data: Buffer.from(makePanelInstructions("Panel 1", "P1"), "utf8") },
    { name: "ab_trials.json", data: p1JsonBytes },
    ...panel1Clips.slice(0, 30),
  ]);
  const p1Part2 = createTarGz(panel1Clips.slice(30, 60));

  const p2Part1 = createTarGz([
    { name: "LISTENER_INSTRUCTIONS.md", data: Buffer.from(makePanelInstructions("Panel 2", "P2"), "utf8") },
    { name: "ab_trials.json", data: p2JsonBytes },
    ...panel2Clips.slice(0, 30),
  ]);
  const p2Part2 = createTarGz(panel2Clips.slice(30, 60));

  const task2TarGz = createTarGz([
    { name: "TASK2_INSTRUCTIONS.md", data: Buffer.from(task2InstructionsMd, "utf8") },
    { name: "audio_attribution_trials.json", data: attrJsonBytes },
    ...attrClips,
  ]);

  writeFileSync(join(outDir, "st006_panel1_part1.tar.gz"), p1Part1);
  writeFileSync(join(outDir, "st006_panel1_part2.tar.gz"), p1Part2);
  writeFileSync(join(outDir, "st006_panel2_part1.tar.gz"), p2Part1);
  writeFileSync(join(outDir, "st006_panel2_part2.tar.gz"), p2Part2);
  writeFileSync(join(outDir, "st006_task2_audio_attr.tar.gz"), task2TarGz);

  // Cryptographically seal the answer key with RSA-OAEP-SHA256 + AES-256-GCM (zero plaintext key written!)
  const sealedKeyObj = {
    schema: "uncommons.bar6.sealed_listening_key.v2",
    model: DATA.model,
    pack_id: DATA.pack_id,
    pack_manifest_sha256: DATA.pack_manifest_sha256,
    model_weights_sha256: DATA.model_weights_sha256,
    inference_receipt_sha256: DATA.inference_receipt_sha256,
    panel_1_clips: keyPanel1Clips,
    panel_1_trials: p1Built.keyTrials,
    panel_2_clips: keyPanel2Clips,
    panel_2_trials: p2Built.keyTrials,
    audio_attribution_trials: keyAttrTrials,
  };
  const keyBytes = Buffer.from(JSON.stringify(sealedKeyObj, null, 2), "utf8");
  const sealed = sealKeyEnvelope(keyBytes);
  const keySha = sealed.plaintextSha256;
  writeFileSync(join(outDir, "st006_sealed_key.enc.json"), sealed.envelopeJson);

  // Separate audit bundle & report (NO opaque clip mapping inside audit report to avoid unsealing listener packs!)
  const auditReport = {
    schema: "uncommons.bar6.audit_report.v2",
    model: DATA.model,
    pack_id: DATA.pack_id,
    pack_manifest_sha256: DATA.pack_manifest_sha256,
    model_weights_sha256: DATA.model_weights_sha256,
    inference_receipt_sha256: DATA.inference_receipt_sha256,
    voice_pack_id: "pack_7567961acff9",
    caller_voice: "voices/harper.safetensors",
    assistant_voice: "voices/caramel_juniper_v8.safetensors",
    sample_rate: SAMPLE_RATE,
    scenarios_total: DATA.scenarios.length,
    panel_design: "complementary_isolated_2panel_degree1_#29873",
    panel_1: {
      trials: p1Built.blindTrials.length,
      clips: panel1Clips.length,
      max_filename_degree: p1Built.maxDegree,
      cross_trial_hash_collisions: p1Built.crossTrialHashCollisions,
      archives: {
        "st006_panel1_part1.tar.gz": { bytes: p1Part1.length, sha256: sha256(p1Part1) },
        "st006_panel1_part2.tar.gz": { bytes: p1Part2.length, sha256: sha256(p1Part2) },
      },
    },
    panel_2: {
      trials: p2Built.blindTrials.length,
      clips: panel2Clips.length,
      max_filename_degree: p2Built.maxDegree,
      cross_trial_hash_collisions: p2Built.crossTrialHashCollisions,
      archives: {
        "st006_panel2_part1.tar.gz": { bytes: p2Part1.length, sha256: sha256(p2Part1) },
        "st006_panel2_part2.tar.gz": { bytes: p2Part2.length, sha256: sha256(p2Part2) },
      },
    },
    task2_audio_attr: {
      clips: blindAttrTrials.length,
      policy_blocks: attrPolicyBlocks,
      archive: { "st006_task2_audio_attr.tar.gz": { bytes: task2TarGz.length, sha256: sha256(task2TarGz) } },
    },
    sealed_key_sha256: keySha,
    sealed_key_pubkey_sha256: sealed.pubkeySha256,
    sealed_key_envelope_sha256: sha256(sealed.envelopeJson),
    invariant_failures: invariantFailures,
    rows: auditRows,
  };
  const auditReportBytes = Buffer.from(JSON.stringify(auditReport, null, 2), "utf8");
  writeFileSync(join(outDir, "st006_audit_report.json"), auditReportBytes);
  const auditP1 = createTarGz([{ name: "st006_audit_report.json", data: auditReportBytes }, ...auditEntries.slice(0, 15)]);
  const auditP2 = createTarGz(auditEntries.slice(15));
  writeFileSync(join(outDir, "st006_audit_stems_p1.tar.gz"), auditP1);
  writeFileSync(join(outDir, "st006_audit_stems_p2.tar.gz"), auditP2);

  console.log("\n=== ST-006 v3 BAR #6 ISOLATED 2-PANEL BLIND LISTENING SUMMARY ===");
  console.log(JSON.stringify({
    scenarios: DATA.scenarios.length,
    panel_1: auditReport.panel_1,
    panel_2: auditReport.panel_2,
    task2_audio_attr: auditReport.task2_audio_attr,
    audit_stems_p1_bytes: auditP1.length,
    audit_stems_p1_sha256: sha256(auditP1),
    audit_stems_p2_bytes: auditP2.length,
    audit_stems_p2_sha256: sha256(auditP2),
    sealed_key_sha256: keySha,
    invariant_failures: invariantFailures,
  }, null, 2));

  if (invariantFailures > 0) {
    console.error(`FAIL-CLOSED: ${invariantFailures} ST-006 listening bundle invariants failed!`);
    process.exit(1);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
