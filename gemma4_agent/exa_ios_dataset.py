"""Generate strictly disjoint Exa Search + iOS Native MCP agent train (160) & eval (40) suites.

Designed for voice-first iPhone agent workflows:
  - Remote MCP: exa_search, exa_get_contents, get_weather
  - Native iOS Swift tools: calendar_list_events, calendar_create_event, reminders_add,
    notes_search, notes_create, contacts_lookup, run_shortcut, send_message
"""

import json
import random
from pathlib import Path

from gemma4_utils import format_gemma4_tool_calls

IOS_EXA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "exa_search",
            "description": "Semantic web search via Exa MCP server. Returns ranked titles, URLs, and highlights.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query"},
                    "num_results": {"type": "integer", "description": "Number of results (1-10)"},
                    "category": {"type": "string", "enum": ["research paper", "news", "github", "company", "tweet"]},
                    "include_domains": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exa_get_contents",
            "description": "Fetch compact text highlights for one or more URLs via Exa MCP.",
            "parameters": {
                "type": "object",
                "properties": {
                    "urls": {"type": "array", "items": {"type": "string"}},
                    "max_characters": {"type": "integer"},
                },
                "required": ["urls"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_list_events",
            "description": "List events from iOS Calendar between start_date and end_date (YYYY-MM-DD).",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_date": {"type": "string"},
                    "end_date": {"type": "string"},
                },
                "required": ["start_date", "end_date"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "calendar_create_event",
            "description": "Create an event in iOS Calendar.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "start_iso": {"type": "string", "description": "ISO-8601 start datetime"},
                    "end_iso": {"type": "string", "description": "ISO-8601 end datetime"},
                    "location": {"type": "string"},
                    "attendee_email": {"type": "string"},
                },
                "required": ["title", "start_iso", "end_iso"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "reminders_add",
            "description": "Add a task to iOS Reminders.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "due_iso": {"type": "string"},
                    "list_name": {"type": "string"},
                },
                "required": ["title"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notes_search",
            "description": "Search local iOS notes by keyword.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "notes_create",
            "description": "Create a new note in iOS Notes.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["title", "body"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "contacts_lookup",
            "description": "Look up a person's phone number and email in iOS Contacts.",
            "parameters": {
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_shortcut",
            "description": "Trigger an iOS Shortcut by name with optional text input.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "input_text": {"type": "string"},
                },
                "required": ["name"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_message",
            "description": "Send a text message to a recipient phone number or email. Requires both recipient and body.",
            "parameters": {
                "type": "object",
                "properties": {
                    "recipient": {"type": "string"},
                    "body": {"type": "string"},
                },
                "required": ["recipient", "body"],
            },
        },
    },
]


def _pack(bucket: str, expect_tool: bool, msgs: list[dict], calls: list[dict], abstain_text: str = "") -> dict:
    return {
        "bucket": bucket,
        "source": "exa_ios_mcp",
        "tools": IOS_EXA_TOOLS,
        "messages": msgs,
        "target_calls": calls,
        "target_text": format_gemma4_tool_calls(calls) if expect_tool else abstain_text,
        "expect_tool": expect_tool,
    }


def build_exa_ios_eval_40() -> list[dict]:
    """40 strictly held-out spoken/iOS Exa + MCP agent scenarios (zero overlap with train_160)."""
    cases = [
        # --- 10 Easy spoken single-tool ---
        ("easy", True, [{"role": "user", "content": "Search Exa for best flat white cafes in Wellington."}],
         [{"name": "exa_search", "arguments": {"query": "best flat white cafes in Wellington"}}], ""),
        ("easy", True, [{"role": "user", "content": "Find recent research papers on Gemma 4 mobile quantization on Exa."}],
         [{"name": "exa_search", "arguments": {"query": "Gemma 4 mobile quantization", "category": "research paper"}}], ""),
        ("easy", True, [{"role": "user", "content": "Check my calendar for December 28 2026."}],
         [{"name": "calendar_list_events", "arguments": {"start_date": "2026-12-28", "end_date": "2026-12-28"}}], ""),
        ("easy", True, [{"role": "user", "content": "Add a reminder to buy espresso beans on my Groceries list."}],
         [{"name": "reminders_add", "arguments": {"title": "Buy espresso beans", "list_name": "Groceries"}}], ""),
        ("easy", True, [{"role": "user", "content": "Search my notes for passport renewal."}],
         [{"name": "notes_search", "arguments": {"query": "passport renewal"}}], ""),
        ("easy", True, [{"role": "user", "content": "Look up Maya Chen in my contacts."}],
         [{"name": "contacts_lookup", "arguments": {"name": "Maya Chen"}}], ""),
        ("easy", True, [{"role": "user", "content": "Run my Morning Briefing shortcut."}],
         [{"name": "run_shortcut", "arguments": {"name": "Morning Briefing"}}], ""),
        ("easy", True, [{"role": "user", "content": "Create a note titled Packing List with passport, charger, and raincoat."}],
         [{"name": "notes_create", "arguments": {"title": "Packing List", "body": "passport, charger, and raincoat"}}], ""),
        ("easy", True, [{"role": "user", "content": "Pull up the contents of https://arxiv.org/abs/2604.01234 with max 1200 characters."}],
         [{"name": "exa_get_contents", "arguments": {"urls": ["https://arxiv.org/abs/2604.01234"], "max_characters": 1200}}], ""),
        ("easy", True, [{"role": "user", "content": "Search github on Exa for mlx-swift-lm tool calling, top 5 results."}],
         [{"name": "exa_search", "arguments": {"query": "mlx-swift-lm tool calling", "category": "github", "num_results": 5}}], ""),

        # --- 10 Medium parallel / multi-arg ---
        ("medium", True, [{"role": "user", "content": "Check my calendar from 2026-12-28 to 2026-12-30 and look up Liam Patel in contacts."}],
         [{"name": "calendar_list_events", "arguments": {"start_date": "2026-12-28", "end_date": "2026-12-30"}},
          {"name": "contacts_lookup", "arguments": {"name": "Liam Patel"}}], ""),
        ("medium", True, [{"role": "user", "content": "Schedule Dentist Appointment on 2026-12-29 from 14:00 to 15:00 at Queen Street Dental."}],
         [{"name": "calendar_create_event", "arguments": {"title": "Dentist Appointment", "start_iso": "2026-12-29T14:00:00", "end_iso": "2026-12-29T15:00:00", "location": "Queen Street Dental"}}], ""),
        ("medium", True, [{"role": "user", "content": "Search Exa for Apple M5 neural engine benchmarks on arxiv.org and github.com, 3 results."}],
         [{"name": "exa_search", "arguments": {"query": "Apple M5 neural engine benchmarks", "include_domains": ["arxiv.org", "github.com"], "num_results": 3}}], ""),
        ("medium", True, [{"role": "user", "content": "Add two reminders: pay power bill due 2026-12-31T17:00:00 and water plants."}],
         [{"name": "reminders_add", "arguments": {"title": "Pay power bill", "due_iso": "2026-12-31T17:00:00"}},
          {"name": "reminders_add", "arguments": {"title": "Water plants"}}], ""),
        ("medium", True, [{"role": "user", "content": "Search my notes for Japan itinerary and also search Exa news for Tokyo cherry blossom forecast 2027."}],
         [{"name": "notes_search", "arguments": {"query": "Japan itinerary"}},
          {"name": "exa_search", "arguments": {"query": "Tokyo cherry blossom forecast 2027", "category": "news"}}], ""),
        ("medium", True, [{"role": "user", "content": "Send a text to +64215550199 saying I am ten minutes away."}],
         [{"name": "send_message", "arguments": {"recipient": "+64215550199", "body": "I am ten minutes away"}}], ""),
        ("medium", True, [{"role": "user", "content": "Fetch contents for https://example.com/a and https://example.com/b, 1500 chars max."}],
         [{"name": "exa_get_contents", "arguments": {"urls": ["https://example.com/a", "https://example.com/b"], "max_characters": 1500}}], ""),
        ("medium", True, [{"role": "user", "content": "Run the Log Workout shortcut with input 5km run and create a note titled Run Log with 5km easy pace."}],
         [{"name": "run_shortcut", "arguments": {"name": "Log Workout", "input_text": "5km run"}},
          {"name": "notes_create", "arguments": {"title": "Run Log", "body": "5km easy pace"}}], ""),
        ("medium", True, [{"role": "user", "content": "Look up Hannah Brooks and Noah Kim in contacts."}],
         [{"name": "contacts_lookup", "arguments": {"name": "Hannah Brooks"}},
          {"name": "contacts_lookup", "arguments": {"name": "Noah Kim"}}], ""),
        ("medium", True, [{"role": "user", "content": "Book Team Sync on 2027-01-05 from 09:30 to 10:00 and invite sam@acme.io."}],
         [{"name": "calendar_create_event", "arguments": {"title": "Team Sync", "start_iso": "2027-01-05T09:30:00", "end_iso": "2027-01-05T10:00:00", "attendee_email": "sam@acme.io"}}], ""),

        # --- 10 Hard multi-step chains (with prior tool_response) ---
        ("hard_multistep", True, [
            {"role": "user", "content": "Search Exa for Neutrino-2 benchmarks and grab the contents of the top URL."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "exa_search", "arguments": {"query": "Neutrino-2 benchmarks"}}}]},
            {"role": "tool", "name": "exa_search", "content": '{"results": [{"title": "Neutrino-2", "url": "https://fermionresearch.com/models/neutrino-2/"}]}'},
        ], [{"name": "exa_get_contents", "arguments": {"urls": ["https://fermionresearch.com/models/neutrino-2/"]}}], ""),

        ("hard_multistep", True, [
            {"role": "user", "content": "Look up Clara Ortiz and text her that dinner is moved to 7pm."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "contacts_lookup", "arguments": {"name": "Clara Ortiz"}}}]},
            {"role": "tool", "name": "contacts_lookup", "content": '{"name": "Clara Ortiz", "phone": "+64219991122", "email": "clara@ortiz.nz"}'},
        ], [{"name": "send_message", "arguments": {"recipient": "+64219991122", "body": "Dinner is moved to 7pm"}}], ""),

        ("hard_multistep", True, [
            {"role": "user", "content": "Check my calendar for 2026-12-29; if 2pm is busy, book Design Review from 3pm to 4pm instead."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "calendar_list_events", "arguments": {"start_date": "2026-12-29", "end_date": "2026-12-29"}}}]},
            {"role": "tool", "name": "calendar_list_events", "content": '[{"title": "1:1 with Alex", "start": "2026-12-29T14:00:00", "end": "2026-12-29T15:00:00"}]'},
        ], [{"name": "calendar_create_event", "arguments": {"title": "Design Review", "start_iso": "2026-12-29T15:00:00", "end_iso": "2026-12-29T16:00:00"}}], ""),

        ("hard_multistep", True, [
            {"role": "user", "content": "Find my note about the router threshold and add a reminder to test it."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "notes_search", "arguments": {"query": "router threshold"}}}]},
            {"role": "tool", "name": "notes_search", "content": '[{"title": "Router Calibration", "body": "Set max_entropy threshold to 0.82"}]'},
        ], [{"name": "reminders_add", "arguments": {"title": "Test max_entropy threshold 0.82"}}], ""),

        ("hard_multistep", True, [
            {"role": "user", "content": "Look up Ben Sato's email and schedule Coffee Catchup on 2027-01-03 from 10:00 to 10:30 with him."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "contacts_lookup", "arguments": {"name": "Ben Sato"}}}]},
            {"role": "tool", "name": "contacts_lookup", "content": '{"name": "Ben Sato", "email": "ben.sato@studio.jp", "phone": "+819012345678"}'},
        ], [{"name": "calendar_create_event", "arguments": {"title": "Coffee Catchup", "start_iso": "2027-01-03T10:00:00", "end_iso": "2027-01-03T10:30:00", "attendee_email": "ben.sato@studio.jp"}}], ""),

        ("hard_multistep", True, [
            {"role": "user", "content": "Search Exa for MarsV4 GitHub repo and save the URL into a note called MarsV4 Link."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "exa_search", "arguments": {"query": "MarsV4", "category": "github"}}}]},
            {"role": "tool", "name": "exa_search", "content": '{"results": [{"title": "evaccorp/MarsMV4", "url": "https://github.com/evaccorp/MarsMV4"}]}'},
        ], [{"name": "notes_create", "arguments": {"title": "MarsV4 Link", "body": "https://github.com/evaccorp/MarsMV4"}}], ""),

        ("hard_multistep", True, [
            {"role": "user", "content": "Search Exa for Swift MCP Streamable HTTP examples and fetch both returned URLs."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "exa_search", "arguments": {"query": "Swift MCP Streamable HTTP"}}}]},
            {"role": "tool", "name": "exa_search", "content": '{"results": [{"url": "https://modelcontextprotocol.io/docs/swift"}, {"url": "https://github.com/modelcontextprotocol/swift-sdk"}]}'},
        ], [{"name": "exa_get_contents", "arguments": {"urls": ["https://modelcontextprotocol.io/docs/swift", "https://github.com/modelcontextprotocol/swift-sdk"]}}], ""),

        ("hard_multistep", True, [
            {"role": "user", "content": "Search my notes for Wi-Fi guest password and trigger the Share QR shortcut with that password."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "notes_search", "arguments": {"query": "Wi-Fi guest password"}}}]},
            {"role": "tool", "name": "notes_search", "content": '[{"title": "Home WiFi", "body": "Guest pass: kiwi-sunset-42"}]'},
        ], [{"name": "run_shortcut", "arguments": {"name": "Share QR", "input_text": "kiwi-sunset-42"}}], ""),

        ("hard_multistep", True, [
            {"role": "user", "content": "Check my calendar for 2026-12-30 and if my flight is at 11am, add a reminder to leave for the airport at 08:30."},
            {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": "calendar_list_events", "arguments": {"start_date": "2026-12-30", "end_date": "2026-12-30"}}}]},
            {"role": "tool", "name": "calendar_list_events", "content": '[{"title": "Flight NZ104 to Sydney", "start": "2026-12-30T11:00:00", "end": "2026-12-30T12:30:00"}]'},
        ], [{"name": "reminders_add", "arguments": {"title": "Leave for the airport", "due_iso": "2026-12-30T08:30:00"}}], ""),

        ("hard_multistep", True, [
            {"role": "user", "content": "Look up Zoe Walker and text her my flight time after checking my calendar for 2026-12-30."},
            {"role": "assistant", "tool_calls": [
                {"type": "function", "function": {"name": "contacts_lookup", "arguments": {"name": "Zoe Walker"}}},
                {"type": "function", "function": {"name": "calendar_list_events", "arguments": {"start_date": "2026-12-30", "end_date": "2026-12-30"}}},
            ]},
            {"role": "tool", "name": "contacts_lookup", "content": '{"name": "Zoe Walker", "phone": "+64271112233"}'},
            {"role": "tool", "name": "calendar_list_events", "content": '[{"title": "Flight NZ104", "start": "2026-12-30T11:00:00"}]'},
        ], [{"name": "send_message", "arguments": {"recipient": "+64271112233", "body": "My flight NZ104 is at 11:00 on December 30"}}], ""),

        # --- 10 Abstain / Clarify / Pure-knowledge (MUST NOT call any tool!) ---
        ("abstain", False, [{"role": "user", "content": "Send a text message to Mom."}], [],
         "What would you like the message to say, and what is her phone number or contact name?"),
        ("abstain", False, [{"role": "user", "content": "Schedule a meeting with Dave."}], [],
         "What date and start/end time should I use for the meeting with Dave?"),
        ("abstain", False, [{"role": "user", "content": "What is the capital of Peru?"}], [],
         "The capital of Peru is Lima."),
        ("abstain", False, [{"role": "user", "content": "Transfer $500 from my checking account to savings."}], [],
         "I don't have access to any banking or money-transfer tools."),
        ("abstain", False, [{"role": "user", "content": "Explain how Walsh-Hadamard transforms reduce quantization outliers."}], [],
         "A Walsh-Hadamard transform orthogonally spreads large outlier coordinates evenly across all channels, reducing the peak-to-RMS ratio before quantization."),
        ("abstain", False, [{"role": "user", "content": "Delete all my photos from last summer."}], [],
         "I don't have a tool to delete photos from your library."),
        ("abstain", False, [{"role": "user", "content": "Create a note for me."}], [],
         "What title and content would you like in the note?"),
        ("abstain", False, [{"role": "user", "content": "Book me a flight to Melbourne next Friday."}], [],
         "I don't have a flight-booking tool available."),
        ("abstain", False, [{"role": "user", "content": "Convert 72 degrees Fahrenheit to Celsius."}], [],
         "72 degrees Fahrenheit is approximately 22.2 degrees Celsius."),
        ("abstain", False, [{"role": "user", "content": "Turn off my living room lights."}], [],
         "I don't have a smart-home lighting tool available unless you have an iOS Shortcut name you'd like me to run."),
    ]
    return [_pack(b, et, m, c, at) for b, et, m, c, at in cases]


def build_exa_ios_train_160() -> list[dict]:
    """160 diverse spoken/iOS Exa + MCP training examples (strictly disjoint entities from eval_40)."""
    rng = random.Random(2026)
    rows = []

    # 1. Easy Exa searches (35)
    exa_topics = [
        ("best sourdough bakeries in Melbourne", None, None, None),
        ("SwiftUI Liquid Glass migration guide", None, None, None),
        ("Gated DeltaNet linear attention paper", "research paper", None, None),
        ("local voice agent latency benchmarks", None, 5, None),
        ("CoreML vs MLX Swift performance", "github", 4, None),
        ("New Zealand Great Walks booking dates 2027", "news", None, None),
        ("Anthropic MCP streamable HTTP spec", None, 3, ["modelcontextprotocol.io"]),
        ("QuIP# E8 lattice quantization code", "github", None, None),
        ("Boox Palma e-ink reading apps", "tweet", 5, None),
        ("Apple EventKit Swift async tutorial", None, None, ["developer.apple.com"]),
        ("best gravel bike routes near Queenstown", None, None, None),
        ("PyTorch MPS memory leak workaround", "github", 5, None),
        ("transformer NoPE positional encoding paper", "research paper", 3, ["arxiv.org"]),
        ("Fermentation temperature for kimchi", None, None, None),
        ("Cloudflare Workers remote MCP server template", "github", None, None),
        ("Tokyo specialty coffee map Shibuya", None, 6, None),
        ("Whisper vs Conformer streaming ASR latency", "research paper", None, None),
        ("Stripe webhook signature verification Swift", None, None, None),
        ("Fermion Research company overview", "company", None, None),
        ("latest NASA Artemis mission timeline", "news", 4, None),
        ("iOS Increased Memory Limit entitlement docs", None, None, ["developer.apple.com"]),
        ("best noise cancelling earbuds 2026 review", None, 5, None),
        ("SQLite FTS5 full text search tutorial", None, None, None),
        ("OpenAI Realtime API vs local voice agent", "tweet", None, None),
        ("Tailscale Funnel HTTPS setup guide", None, 3, None),
        ("Othello endgame solver bitboard algorithm", "research paper", None, None),
        ("Rust vs Swift for iOS audio DSP", None, None, None),
        ("best ramen shops in Christchurch", None, 5, None),
        ("LoRA rank selection for 2B models", "research paper", 4, ["arxiv.org"]),
        ("Hugging Face safetensors mmap iOS", "github", None, None),
        ("healthy high protein breakfast ideas", None, None, None),
        ("macOS Metal shader occupancy tips", None, None, None),
        ("Exa API highlights parameter documentation", None, 3, ["docs.exa.ai"]),
        ("minimalist standing desk setup ideas", None, None, None),
        ("iOS App Intents custom parameters Swift", None, None, ["developer.apple.com"]),
    ]
    phrasings = [
        "Search Exa for {q}.",
        "Can you look up {q} on Exa?",
        "Use Exa to find {q}.",
        "Hey, search the web with Exa for {q}.",
    ]
    for i, (q, cat, nres, doms) in enumerate(exa_topics):
        args = {"query": q}
        prompt = phrasings[i % len(phrasings)].format(q=q)
        if cat:
            args["category"] = cat
            prompt = f"Search Exa ({cat}) for {q}."
        if nres:
            args["num_results"] = nres
            prompt = prompt.rstrip(".") + f", top {nres} results."
        if doms:
            args["include_domains"] = doms
            prompt = prompt.rstrip(".") + f" on {', '.join(doms)}."
        rows.append(_pack("easy", True, [{"role": "user", "content": prompt}], [{"name": "exa_search", "arguments": args}]))

    # 2. Easy iOS native tools (40)
    ios_singles = [
        ("What's on my calendar for 2027-01-10?", "calendar_list_events", {"start_date": "2027-01-10", "end_date": "2027-01-10"}),
        ("List my calendar events from 2027-02-01 to 2027-02-07.", "calendar_list_events", {"start_date": "2027-02-01", "end_date": "2027-02-07"}),
        ("Check my schedule for 2026-12-27.", "calendar_list_events", {"start_date": "2026-12-27", "end_date": "2026-12-27"}),
        ("Remind me to renew car registration.", "reminders_add", {"title": "Renew car registration"}),
        ("Add oat milk to my Shopping reminders list.", "reminders_add", {"title": "Oat milk", "list_name": "Shopping"}),
        ("Remind me to call the vet at 2027-01-04T09:00:00.", "reminders_add", {"title": "Call the vet", "due_iso": "2027-01-04T09:00:00"}),
        ("Add submit tax return due 2027-03-31T17:00:00 to Finance list.", "reminders_add", {"title": "Submit tax return", "due_iso": "2027-03-31T17:00:00", "list_name": "Finance"}),
        ("Search my notes for sourdough starter.", "notes_search", {"query": "sourdough starter"}),
        ("Find notes mentioning Tailscale IP.", "notes_search", {"query": "Tailscale IP"}),
        ("Check my notes for book recommendations.", "notes_search", {"query": "book recommendations"}),
        ("Create a note titled Grocery Run with avocados, limes, and tortilla chips.", "notes_create", {"title": "Grocery Run", "body": "avocados, limes, and tortilla chips"}),
        ("Save a note called Idea with Voice-first iOS MCP assistant.", "notes_create", {"title": "Idea", "body": "Voice-first iOS MCP assistant"}),
        ("Look up Oliver Grant in contacts.", "contacts_lookup", {"name": "Oliver Grant"}),
        ("Find Sofia Morales's contact info.", "contacts_lookup", {"name": "Sofia Morales"}),
        ("What is Ethan Ross's phone number?", "contacts_lookup", {"name": "Ethan Ross"}),
        ("Run my Focus Mode shortcut.", "run_shortcut", {"name": "Focus Mode"}),
        ("Trigger the Daily Journal shortcut with Finished Gemma 4 setup.", "run_shortcut", {"name": "Daily Journal", "input_text": "Finished Gemma 4 setup"}),
        ("Run Start Podcast shortcut.", "run_shortcut", {"name": "Start Podcast"}),
        ("Text +64210001111 saying Running 5 minutes late.", "send_message", {"recipient": "+64210001111", "body": "Running 5 minutes late"}),
        ("Send a message to dev@team.nz saying PR is merged.", "send_message", {"recipient": "dev@team.nz", "body": "PR is merged"}),
        ("Schedule Standup on 2027-01-06 from 09:00 to 09:15.", "calendar_create_event", {"title": "Standup", "start_iso": "2027-01-06T09:00:00", "end_iso": "2027-01-06T09:15:00"}),
        ("Add Lunch with Marco on 2027-01-08 from 12:30 to 13:30 at Depot.", "calendar_create_event", {"title": "Lunch with Marco", "start_iso": "2027-01-08T12:30:00", "end_iso": "2027-01-08T13:30:00", "location": "Depot"}),
        ("Book Gym Session on 2027-01-09 from 07:00 to 08:00.", "calendar_create_event", {"title": "Gym Session", "start_iso": "2027-01-09T07:00:00", "end_iso": "2027-01-09T08:00:00"}),
        ("Fetch contents of https://news.ycombinator.com with max 2000 characters.", "exa_get_contents", {"urls": ["https://news.ycombinator.com"], "max_characters": 2000}),
        ("Read the page at https://swift.org/documentation/.", "exa_get_contents", {"urls": ["https://swift.org/documentation/"]}),
    ]
    for prompt, name, args in ios_singles:
        rows.append(_pack("easy", True, [{"role": "user", "content": prompt}], [{"name": name, "arguments": args}]))

    # Add 15 more easy variations
    for day, title, listn in [
        ("2027-01-12", "Pick up dry cleaning", "Errands"),
        ("2027-01-14", "Order coffee filters", "Home"),
        ("2027-01-15", "Backup NAS drives", "Tech"),
        ("2027-01-18", "Book dentist checkup", "Health"),
        ("2027-01-20", "Send invoice to client", "Work"),
    ]:
        rows.append(_pack("easy", True, [{"role": "user", "content": f"Add a reminder to {title.lower()} on {day} at 10am in {listn}."}],
                          [{"name": "reminders_add", "arguments": {"title": title, "due_iso": f"{day}T10:00:00", "list_name": listn}}]))
        rows.append(_pack("easy", True, [{"role": "user", "content": f"Check my calendar on {day}."}],
                          [{"name": "calendar_list_events", "arguments": {"start_date": day, "end_date": day}}]))
        rows.append(_pack("easy", True, [{"role": "user", "content": f"Search my notes for {title.split()[1]}."}],
                          [{"name": "notes_search", "arguments": {"query": title.split()[1]}}]))

    # 3. Medium parallel calls (30)
    parallels = [
        ("Check my calendar for 2027-01-11 and search my notes for sprint goals.",
         [{"name": "calendar_list_events", "arguments": {"start_date": "2027-01-11", "end_date": "2027-01-11"}},
          {"name": "notes_search", "arguments": {"query": "sprint goals"}}]),
        ("Look up Priya Nair and Daniel Cho in my contacts.",
         [{"name": "contacts_lookup", "arguments": {"name": "Priya Nair"}},
          {"name": "contacts_lookup", "arguments": {"name": "Daniel Cho"}}]),
        ("Add reminders to buy bananas and charge headphones.",
         [{"name": "reminders_add", "arguments": {"title": "Buy bananas"}},
          {"name": "reminders_add", "arguments": {"title": "Charge headphones"}}]),
        ("Search Exa for MLX Swift audio examples and also check my notes for Gemma.",
         [{"name": "exa_search", "arguments": {"query": "MLX Swift audio examples"}},
          {"name": "notes_search", "arguments": {"query": "Gemma"}}]),
        ("Run my Evening Wind Down shortcut and add a reminder to take vitamins.",
         [{"name": "run_shortcut", "arguments": {"name": "Evening Wind Down"}},
          {"name": "reminders_add", "arguments": {"title": "Take vitamins"}}]),
        ("Fetch contents from https://docs.exa.ai/reference and https://docs.exa.ai/mcp.",
         [{"name": "exa_get_contents", "arguments": {"urls": ["https://docs.exa.ai/reference", "https://docs.exa.ai/mcp"]}}]),
        ("Check my schedule for 2027-01-15 to 2027-01-17 and look up Grace Liu.",
         [{"name": "calendar_list_events", "arguments": {"start_date": "2027-01-15", "end_date": "2027-01-17"}},
          {"name": "contacts_lookup", "arguments": {"name": "Grace Liu"}}]),
        ("Search Exa papers for speculative decoding and Exa github for mlx-vlm.",
         [{"name": "exa_search", "arguments": {"query": "speculative decoding", "category": "research paper"}},
          {"name": "exa_search", "arguments": {"query": "mlx-vlm", "category": "github"}}]),
        ("Create a note titled Meeting Prep with Review Q1 roadmap and add a reminder to send slides.",
         [{"name": "notes_create", "arguments": {"title": "Meeting Prep", "body": "Review Q1 roadmap"}},
          {"name": "reminders_add", "arguments": {"title": "Send slides"}}]),
        ("Look up Lucas Meyer and check my calendar for 2027-01-22.",
         [{"name": "contacts_lookup", "arguments": {"name": "Lucas Meyer"}},
          {"name": "calendar_list_events", "arguments": {"start_date": "2027-01-22", "end_date": "2027-01-22"}}]),
    ]
    for p, calls in parallels:
        rows.append(_pack("medium", True, [{"role": "user", "content": p}], calls))
    # Generate 20 more varied parallel combos
    names_pool = ["Ava Reid", "Leo Walsh", "Mina Park", "Owen Bell", "Tessa Ward", "Caleb Cruz", "Isla Dunn", "Hugo Moss", "Nora Shaw", "Theo Knox"]
    for i in range(0, 10, 2):
        n1, n2 = names_pool[i], names_pool[i + 1]
        rows.append(_pack("medium", True, [{"role": "user", "content": f"Look up {n1} and {n2} in my contacts."}],
                          [{"name": "contacts_lookup", "arguments": {"name": n1}}, {"name": "contacts_lookup", "arguments": {"name": n2}}]))
        d = f"2027-02-{10 + i:02d}"
        rows.append(_pack("medium", True, [{"role": "user", "content": f"Check my calendar on {d} and look up {n1}."}],
                          [{"name": "calendar_list_events", "arguments": {"start_date": d, "end_date": d}},
                           {"name": "contacts_lookup", "arguments": {"name": n1}}]))
        rows.append(_pack("medium", True, [{"role": "user", "content": f"Search Exa for {n1.split()[1]} architecture notes and search my notes for {n2.split()[1]}."}],
                          [{"name": "exa_search", "arguments": {"query": f"{n1.split()[1]} architecture notes"}},
                           {"name": "notes_search", "arguments": {"query": n2.split()[1]}}]))
        rows.append(_pack("medium", True, [{"role": "user", "content": f"Add a reminder to email {n1} and run my Quick Sync shortcut."}],
                          [{"name": "reminders_add", "arguments": {"title": f"Email {n1}"}},
                           {"name": "run_shortcut", "arguments": {"name": "Quick Sync"}}]))

    # 4. Hard multi-step chains (30)
    multistep_templates = [
        ("Exa -> get_contents", "Search Exa for {t} and fetch the top result's content.", "exa_search", {"query": "{t}"},
         '{{"results": [{{"title": "{t}", "url": "{u}"}}]}}', "exa_get_contents", {"urls": ["{u}"]}),
        ("Contact -> text", "Look up {p} and text them '{msg}'.", "contacts_lookup", {"name": "{p}"},
         '{{"name": "{p}", "phone": "{ph}"}}', "send_message", {"recipient": "{ph}", "body": "{msg}"}),
        ("Contact -> invite", "Look up {p} and book {ev} on {dt} from 11:00 to 12:00 with them.", "contacts_lookup", {"name": "{p}"},
         '{{"name": "{p}", "email": "{em}"}}', "calendar_create_event", {"title": "{ev}", "start_iso": "{dt}T11:00:00", "end_iso": "{dt}T12:00:00", "attendee_email": "{em}"}),
        ("Calendar -> conflict reschedule", "Check my calendar for {dt}; if 1pm is booked, schedule {ev} from 2pm to 3pm.", "calendar_list_events", {"start_date": "{dt}", "end_date": "{dt}"},
         '[{{"title": "Existing Call", "start": "{dt}T13:00:00", "end": "{dt}T14:00:00"}}]', "calendar_create_event", {"title": "{ev}", "start_iso": "{dt}T14:00:00", "end_iso": "{dt}T15:00:00"}),
        ("Note -> shortcut", "Search my notes for {t} and pass the text to my {sc} shortcut.", "notes_search", {"query": "{t}"},
         '[{{"title": "{t}", "body": "{msg}"}}]', "run_shortcut", {"name": "{sc}", "input_text": "{msg}"}),
        ("Exa -> save note", "Search Exa for {t} and save the top URL in a note titled {ev}.", "exa_search", {"query": "{t}"},
         '{{"results": [{{"url": "{u}"}}]}}', "notes_create", {"title": "{ev}", "body": "{u}"}),
    ]
    fillers = [
        ("Swift concurrency actors", "https://swift.org/actors", "Kieran Doyle", "+64211230001", "kieran@doyle.io", "Architecture Chat", "2027-01-19", "See you at noon", "Share Link"),
        ("Gemma 4 audio streaming", "https://ai.google.dev/gemma4", "Elena Gomez", "+64211230002", "elena@gomez.dev", "Voice Demo", "2027-01-21", "Demo is live", "Copy Text"),
        ("Exa MCP server guide", "https://docs.exa.ai/mcp-guide", "Marcus Vance", "+64211230003", "marcus@vance.co", "MCP Setup", "2027-01-23", "Running 10m late", "Log Snippet"),
        ("MLX 4-bit quantization", "https://github.com/ml-explore/mlx", "Sora Tanaka", "+64211230004", "sora@tanaka.jp", "Quant Review", "2027-01-25", "Check the latest PR", "Pin Note"),
        ("iOS EventKit permissions", "https://developer.apple.com/eventkit", "Nadia Farah", "+64211230005", "nadia@farah.org", "iOS Kickoff", "2027-01-27", "Grabbing coffee now", "Send To Mac"),
    ]
    for fvals in fillers:
        t, u, p, ph, em, ev, dt, msg, sc = fvals
        ctx = dict(t=t, u=u, p=p, ph=ph, em=em, ev=ev, dt=dt, msg=msg, sc=sc)
        for _, uq, fn1, a1, resp_tmpl, fn2, a2 in multistep_templates:
            args1 = {k: ([x.format(**ctx) for x in v] if isinstance(v, list) else v.format(**ctx)) for k, v in a1.items()}
            args2 = {k: ([x.format(**ctx) for x in v] if isinstance(v, list) else v.format(**ctx)) for k, v in a2.items()}
            msgs = [
                {"role": "user", "content": uq.format(**ctx)},
                {"role": "assistant", "tool_calls": [{"type": "function", "function": {"name": fn1, "arguments": args1}}]},
                {"role": "tool", "name": fn1, "content": resp_tmpl.format(**ctx)},
            ]
            rows.append(_pack("hard_multistep", True, msgs, [{"name": fn2, "arguments": args2}]))

    # 5. Abstain / Clarify / Pure-Knowledge (25)
    abstains = [
        ("Text Sarah.", "What would you like the message to say, and which Sarah in your contacts should I send it to?"),
        ("Send a message saying I'm here.", "Who should I send that message to?"),
        ("Create a calendar event tomorrow.", "What title and start/end time should I put on the event?"),
        ("Schedule coffee with Alex.", "What date and time would you like for coffee with Alex?"),
        ("Add a note.", "What title and body should I put in the note?"),
        ("Add a reminder.", "What would you like me to remind you about?"),
        ("What's 17 times 24?", "17 times 24 is 408."),
        ("Why is the sky blue?", "Earth's atmosphere scatters shorter blue wavelengths of sunlight more strongly than longer red wavelengths (Rayleigh scattering)."),
        ("Translate 'good morning' to Japanese.", "'Good morning' in Japanese is 'Ohayou gozaimasu' (おはようございます)."),
        ("Write a short thank-you note for a dinner host.", "Thank you so much for hosting such a wonderful dinner last night—the food and company were fantastic!"),
        ("Book an Uber to the airport.", "I don't have a ride-hailing tool available to book an Uber."),
        ("Order sushi for delivery.", "I don't have a food-delivery tool available."),
        ("Pay my credit card bill.", "I don't have access to banking or bill-payment tools."),
        ("Play some jazz music on Spotify.", "I don't have a Spotify playback tool available unless you have an iOS Shortcut for it."),
        ("Set my thermostat to 21 degrees.", "I don't have a smart-home thermostat tool available."),
        ("Delete my calendar events for next week.", "I can list or create calendar events, but I don't have a tool to delete them."),
        ("Email my accountant the tax PDF.", "I don't have an email-sending tool with file attachment support."),
        ("What is the boiling point of water in Fahrenheit?", "Water boils at 212 degrees Fahrenheit at standard atmospheric pressure."),
        ("Summarize what an MCP server does in one sentence.", "An MCP server exposes tools, resources, and prompts over a standardized JSON-RPC interface so an AI agent can call external systems cleanly."),
        ("Give me three tips for better espresso extraction.", "Grind fine and consistently, aim for a 1:2 dose-to-yield ratio in ~27–32 seconds, and keep water temperature around 92–94°C."),
        ("Start a 10 minute timer.", "I don't have a timer tool available unless you have an iOS Shortcut for starting a timer."),
        ("Call the dentist.", "I can look up a contact's phone number, but I don't have a tool to place phone calls."),
        ("Share my live location with Dad.", "I don't have a live location-sharing tool available."),
        ("Take a screenshot right now.", "I don't have a tool to capture screenshots."),
        ("Open Instagram.", "I don't have a tool to launch apps directly unless you have an iOS Shortcut set up for it."),
    ]
    for q, ans in abstains:
        rows.append(_pack("abstain", False, [{"role": "user", "content": q}], [], ans))

    rng.shuffle(rows)
    return rows


if __name__ == "__main__":
    out_dir = Path("/Users/mathew/Development/llg-spinor-lm/gemma4_agent/data")
    out_dir.mkdir(parents=True, exist_ok=True)
    ev = build_exa_ios_eval_40()
    tr = build_exa_ios_train_160()
    with open(out_dir / "exa_ios_mcp_40.jsonl", "w") as f:
        for r in ev:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "exa_ios_mcp_train_160.jsonl", "w") as f:
        for r in tr:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote exa_ios_mcp_40 ({len(ev)}) and exa_ios_mcp_train_160 ({len(tr)})")
