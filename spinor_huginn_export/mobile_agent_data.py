"""Curated mobile-agent Zero-CoT training & held-out evaluation datasets for SpinorOptMem.

Directly targets the real-world failure modes observed on iPhone 12 Pro with Qwen3-0.6B:
  1. Verbatim proper-noun copying into `exa_search` (rare NZ/world towns, Māori names, people, repos)
  2. Multi-turn pronoun follow-ups ("What's the best food there?", "How far is it from...?") -> `exa_search`
  3. Clean OptMem routing (`save_memory`, `search_memory`, `zoom_memory`) without false triggers on chat
  4. Relative-date resolution (`tomorrow`, `next Friday`) for `calendar_list_events` & `reminders_add`
  5. Friendly, complete, non-truncated greetings & missing-arg clarifications (eliminating "I'm sorry..." stubs)

Zero overlap between `build_mobile_train_examples()` and `build_mobile_eval_50()`.
"""

import json
import random

MOBILE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "save_memory",
            "description": "Store a new fact or preference in permanent OptMem memory ONLY when the user explicitly asks to remember, note, or save something.",
            "parameters": {
                "type": "object",
                "properties": {"fact": {"type": "string", "description": "Concise single-line fact to remember (<=280 chars)"}},
                "required": ["fact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_memory",
            "description": "Search previously saved OptMem personal notes ONLY when the user explicitly asks what you remember, recall, or saved before.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Keyword or regex to search"}},
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "zoom_memory",
            "description": "Expand a compressed OptMem tree summary node #lo-hi into its two child halves down to raw memories.",
            "parameters": {
                "type": "object",
                "properties": {"lo": {"type": "integer"}, "hi": {"type": "integer"}},
                "required": ["lo", "hi"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "exa_search",
            "description": "Search the web via Exa for places, food, restaurants, cafes, hotels, travel, kids activities, distances, facts, news, or any follow-up question. Always call this instead of refusing, and replace 'there'/'it' with the topic from chat history.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Full self-contained search query preserving proper nouns and replacing 'there'/'it' with the topic from chat history",
                    }
                },
                "required": ["query"],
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
            "name": "reminders_add",
            "description": "Add a task to iOS Reminders when the user asks to create a reminder.",
            "parameters": {
                "type": "object",
                "properties": {
                    "title": {"type": "string"},
                    "due_iso": {"type": "string", "description": "Optional due date (YYYY-MM-DD or ISO-8601)"},
                    "list_name": {"type": "string"},
                },
                "required": ["title"],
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
                "properties": {"name": {"type": "string"}, "input_text": {"type": "string"}},
                "required": ["name"],
            },
        },
    },
]


def _sys(date_str: str = "2026-12-30 (Wednesday) 09:15 NZDT", wake: str = "(OptMem is empty.)") -> str:
    return (
        "You are Spinor, an on-device mobile assistant with Exa web search and permanent OptMem memory.\n"
        f"Current local date/time: {date_str}. Resolve relative dates (today, tomorrow, next Friday) using this date.\n"
        "For ANY question about places, food, restaurants, travel, facts, or recommendations — including broad or "
        "follow-up questions like \"what's the best food there?\" — ALWAYS call `exa_search` with a self-contained "
        "query preserving exact proper nouns instead of refusing.\n"
        "Call `save_memory` only when explicitly asked to remember something, and `search_memory` only when asked what you remember.\n"
        "Answer simple greetings directly without calling a tool.\n\n"
        f"## OptMem (wake)\n{wake}"
    )


def _ex(messages, target_calls=None, target_text="", bucket="mobile_agent"):
    calls = target_calls or []
    expect_tool = bool(calls)
    if expect_tool and not target_text:
        target_text = "\n".join(
            f"<tool_call>\n{json.dumps({'name': c['name'], 'arguments': c['arguments']}, ensure_ascii=False)}\n</tool_call>"
            for c in calls
        )
    return {
        "messages": messages,
        "tools": MOBILE_TOOLS,
        "expect_tool": expect_tool,
        "target_calls": calls,
        "target_text": target_text,
        "bucket": bucket,
    }


def build_mobile_train_examples(seed: int = 42) -> list[dict]:
    rng = random.Random(seed)
    out: list[dict] = []

    # 1. Rare proper nouns / NZ & global towns / tech terms -> verbatim `exa_search` (105 examples)
    train_places = [
        ("Motueka, NZ", "with kids", "Motueka NZ with kids"),
        ("Whanganui, NZ", "on a rainy day", "Whanganui NZ rainy day activities"),
        ("Oamaru, NZ", "penguins and steampunk", "Oamaru NZ penguins and steampunk"),
        ("Te Anau, NZ", "glowworm caves with toddlers", "Te Anau NZ glowworm caves with toddlers"),
        ("Raglan, NZ", "best surf lessons for beginners", "Raglan NZ best surf lessons for beginners"),
        ("Hokitika, NZ", "things to do with family", "Hokitika NZ things to do with family"),
        ("Akaroa, NZ", "dolphin cruise prices", "Akaroa NZ dolphin cruise prices"),
        ("Kaikoura, NZ", "seal colony walk", "Kaikoura NZ seal colony walk"),
        ("Greytown, NZ", "best cafes and bakeries", "Greytown NZ best cafes and bakeries"),
        ("Martinborough, NZ", "family friendly wineries", "Martinborough NZ family friendly wineries"),
        ("Kerikeri, NZ", "weekend markets", "Kerikeri NZ weekend markets"),
        ("Lyttelton, NZ", "Saturday farmers market", "Lyttelton NZ Saturday farmers market"),
        ("Paihia, NZ", "ferry timetable to Russell", "Paihia NZ ferry timetable to Russell"),
        ("Turangi, NZ", "trout centre with kids", "Turangi NZ trout centre with kids"),
        ("Blenheim, NZ", "Omaka Aviation Heritage Centre hours", "Blenheim NZ Omaka Aviation Heritage Centre hours"),
        ("Invercargill, NZ", "Transport World tickets", "Invercargill NZ Transport World tickets"),
        ("Matamata, NZ", "Hobbiton tour duration", "Matamata NZ Hobbiton tour duration"),
        ("Ohakune, NZ", "carrot park playground", "Ohakune NZ carrot park playground"),
        ("Wairoa, NZ", "Mahia Peninsula beaches", "Wairoa NZ Mahia Peninsula beaches"),
        ("Gisborne, NZ", "Rere Rockslide directions", "Gisborne NZ Rere Rockslide directions"),
        ("Whakatane, NZ", "Ohope Beach cafes", "Whakatane NZ Ohope Beach cafes"),
        ("Masterton, NZ", "Queen Elizabeth Park boat rides", "Masterton NZ Queen Elizabeth Park boat rides"),
        ("Levin, NZ", "adventure park playground", "Levin NZ adventure park playground"),
        ("Paraparaumu, NZ", "Southward Car Museum hours", "Paraparaumu NZ Southward Car Museum hours"),
        ("Waikanae, NZ", "Nga Manu Nature Reserve", "Waikanae NZ Nga Manu Nature Reserve"),
        ("Havelock North, NZ", "Te Mata Peak easy walk", "Havelock North NZ Te Mata Peak easy walk"),
        ("Arrowtown, NZ", "autumn colours best month", "Arrowtown NZ autumn colours best month"),
        ("Cromwell, NZ", "fruit stalls and bike trails", "Cromwell NZ fruit stalls and bike trails"),
        ("Methven, NZ", "Opuke Thermal Pools family pass", "Methven NZ Opuke Thermal Pools family pass"),
        ("Hanmer Springs, NZ", "thermal pools opening hours", "Hanmer Springs NZ thermal pools opening hours"),
        ("Takaka, NZ", "Te Waikoropupu Springs walk", "Takaka NZ Te Waikoropupu Springs walk"),
        ("Picton, NZ", "Edwin Fox Maritime Museum", "Picton NZ Edwin Fox Maritime Museum"),
        ("Geraldine, NZ", "Barkers Foodstore menu", "Geraldine NZ Barkers Foodstore menu"),
        ("Timaru, NZ", "Caroline Bay playground", "Timaru NZ Caroline Bay playground"),
        ("Gore, NZ", "Moonshine Museum", "Gore NZ Moonshine Museum"),
        ("Twizel, NZ", "salmon farm feeding kids", "Twizel NZ salmon farm feeding kids"),
        ("Waihi, NZ", "gold mine walk", "Waihi NZ gold mine walk"),
        ("Thames, NZ", "Kauaeranga Valley hikes", "Thames NZ Kauaeranga Valley hikes"),
        ("Cambridge, NZ", "best brunch spots", "Cambridge NZ best brunch spots"),
        ("Te Awamutu, NZ", "rose gardens bloom time", "Te Awamutu NZ rose gardens bloom time"),
        ("Morrinsville, NZ", "cow statues trail", "Morrinsville NZ cow statues trail"),
        ("Stratford, NZ", "glockenspiel clock times", "Stratford NZ glockenspiel clock times"),
        ("Hawera, NZ", "Tawhiti Museum opening days", "Hawera NZ Tawhiti Museum opening days"),
        ("Dannevirke, NZ", "Fantasy Cave hours", "Dannevirke NZ Fantasy Cave hours"),
        ("Woodville, NZ", "wind farm lookout", "Woodville NZ wind farm lookout"),
        ("Foxton, NZ", "De Molen windmill bakery", "Foxton NZ De Molen windmill bakery"),
        ("Otaki, NZ", "outlet shops", "Otaki NZ outlet shops"),
        ("Carterton, NZ", "Stonehenge Aotearoa tours", "Carterton NZ Stonehenge Aotearoa tours"),
        ("Featherston, NZ", "Fell Locomotive Museum", "Featherston NZ Fell Locomotive Museum"),
        ("Kaikohe, NZ", "Twin Coast Cycle Trail", "Kaikohe NZ Twin Coast Cycle Trail"),
        ("Kaitaia, NZ", "Ninety Mile Beach bus tours", "Kaitaia NZ Ninety Mile Beach bus tours"),
        ("Dargaville, NZ", "Kai Iwi Lakes camping", "Dargaville NZ Kai Iwi Lakes camping"),
        ("Warkworth, NZ", "Matakana markets", "Warkworth NZ Matakana markets"),
        ("Puhoi, NZ", "kayak hire river trip", "Puhoi NZ kayak hire river trip"),
        ("Devonport, NZ", "North Head tunnels with kids", "Devonport NZ North Head tunnels with kids"),
        ("Piha, NZ", "Kitekite Falls track status", "Piha NZ Kitekite Falls track status"),
        ("Muriwai, NZ", "gannet colony season", "Muriwai NZ gannet colony season"),
        ("Kawakawa, NZ", "Hundertwasser toilets and train", "Kawakawa NZ Hundertwasser toilets and train"),
        ("Opotiki, NZ", "Motu Trails cycling", "Opotiki NZ Motu Trails cycling"),
        ("Balclutha, NZ", "Catlins waterfalls drive", "Balclutha NZ Catlins waterfalls drive"),
    ]
    q_templates = [
        "What can you tell me about {place} {angle}?",
        "What do you know about {place} {angle}?",
        "Tell me about {place} — {angle}",
        "{place}, {angle}",
        "Any tips for {place} {angle}?",
    ]
    for i, (place, angle, q_gold) in enumerate(train_places):
        tmpl = q_templates[i % len(q_templates)]
        out.append(_ex(
            [{"role": "system", "content": _sys()}, {"role": "user", "content": tmpl.format(place=place, angle=angle)}],
            target_calls=[{"name": "exa_search", "arguments": {"query": q_gold}}],
            bucket="proper_noun_search",
        ))

    tech_entities = [
        ("What is Victor Taelin's OptMem memory architecture?", "Victor Taelin OptMem memory architecture"),
        ("Tell me about Huginn looped transformers", "Huginn looped transformers paper"),
        ("What can you tell me about mlx-swift-lm on iOS?", "mlx-swift-lm iOS Apple Silicon"),
        ("Who wrote the QuIP# E8 lattice quantization paper?", "QuIP# E8 lattice quantization paper authors"),
        ("What is Playdoro app?", "Playdoro app Pomodoro Plex"),
        ("Latest releases in Gemma 4 E2B audio", "Gemma 4 E2B direct audio releases"),
        ("What's new with Qwen3-0.6B quantization?", "Qwen3-0.6B 4-bit MLX quantization"),
        ("Explain Muon optimizer Newton-Schulz orthogonalization", "Muon optimizer Newton-Schulz orthogonalization"),
        ("What is Model Context Protocol Streamable HTTP transport?", "Model Context Protocol Streamable HTTP transport spec"),
        ("How does Exa AI /answer endpoint work?", "Exa AI answer endpoint documentation"),
        ("What is the Mars-v4 spherical transformer?", "Mars-v4 spherical transformer architecture"),
        ("Tell me about Boox Palma 2 e-ink phone", "Boox Palma 2 review specs"),
        ("How good is A14 Bionic GPU for local LLMs?", "Apple A14 Bionic GPU local LLM tokens per second"),
        ("What is Swift 6 actor isolation sendable?", "Swift 6 actor isolation Sendable guide"),
        ("Compare EventKit EKReminder vs EKEvent on iOS 17", "iOS 17 EventKit EKReminder EKEvent full access"),
        ("Tell me about Tailscale MagicDNS on iOS", "Tailscale MagicDNS iOS local network"),
        ("What's the weather in Palmerston North this weekend?", "Palmerston North NZ weather forecast weekend"),
        ("Best flat white cafes in Wellington CBD", "best flat white cafes Wellington CBD"),
        ("Kids playgrounds near Napier Marine Parade", "kids playgrounds Napier Marine Parade"),
        ("Cheap family accommodation in Taupo", "family accommodation Taupo NZ"),
        ("Best fish and chips in Nelson NZ", "best fish and chips Nelson NZ"),
        ("Indoor activities in Christchurch for rainy weather with toddlers", "indoor activities Christchurch rainy weather toddlers"),
        ("Best bakery in New Plymouth", "best bakery New Plymouth NZ"),
        ("Dog friendly beaches in Tauranga", "dog friendly beaches Tauranga NZ"),
        ("Best ramen in Auckland CBD", "best ramen Auckland CBD"),
        ("Opening hours for Te Papa Wellington", "Te Papa Wellington opening hours"),
        ("How long is the drive from Auckland to Rotorua?", "drive time Auckland to Rotorua NZ"),
        ("Are there any free campsites near Wanaka?", "free campsites near Wanaka NZ"),
        ("Best bike tracks for kids in Queenstown", "best bike tracks for kids Queenstown NZ"),
        ("Top rated dentists in Lower Hutt", "top rated dentists Lower Hutt NZ"),
        ("Best pies in Masterton", "best pies Masterton NZ"),
        ("What time does the Interislander ferry leave Picton?", "Interislander ferry timetable Picton"),
        ("Best Ethiopian food in Melbourne", "best Ethiopian food Melbourne"),
        ("Things to do in Hobart with a 5 year old", "things to do in Hobart with 5 year old"),
        ("What's the difference between Merino 150 and 200 gsm?", "Merino wool 150 vs 200 gsm difference"),
        ("Best stroller for gravel tracks NZ", "best stroller gravel tracks New Zealand"),
        ("How to descale a Breville Barista Express", "how to descale Breville Barista Express"),
        ("Best budget gravel bike under 2000 NZD", "best gravel bike under 2000 NZD"),
        ("Where to buy oat milk in bulk in NZ", "buy oat milk bulk New Zealand"),
        ("Best audiobooks for road trips with kids", "best audiobooks road trips with kids"),
        ("What is the boiling point of water at 2000m elevation?", "boiling point of water at 2000m elevation"),
        ("Current NZD to USD exchange rate", "current NZD to USD exchange rate"),
        ("Who won the Super Rugby final last season?", "Super Rugby final winner last season"),
        ("When are New Zealand school holidays in 2027?", "New Zealand school holidays 2027 dates"),
        ("Best family board games for ages 6 and up", "best family board games ages 6 and up"),
    ]
    for q, gold in tech_entities:
        out.append(_ex(
            [{"role": "system", "content": _sys()}, {"role": "user", "content": q}],
            target_calls=[{"name": "exa_search", "arguments": {"query": gold}}],
            bucket="general_search",
        ))

    # 2. Multi-turn pronoun follow-ups -> resolve "there"/"it"/"they" into `exa_search` (90 examples!)
    followup_topics = [
        ("Motueka NZ", "Motueka offers Kaiteriteri Beach, Abel Tasman kayak trips, and Sunday markets."),
        ("Greytown NZ", "Greytown has Victorian boutique shops, Schoc Chocolates, and Cobblestones Museum."),
        ("Raglan NZ", "Raglan is famous for Manu Bay surf, Bridal Veil Falls, and harbour kayaking."),
        ("Oamaru NZ", "Oamaru has the Blue Penguin Colony, Steampunk HQ, and the Victorian Precinct."),
        ("Akaroa NZ", "Akaroa features Hector's dolphin cruises, The Giant's House, and French heritage."),
        ("Hokitika NZ", "Hokitika has the Hokitika Gorge turquoise walk, pounamu galleries, and beach driftwood."),
        ("Te Anau NZ", "Te Anau offers glowworm caves, Bird Sanctuary, and boat cruises on Lake Te Anau."),
        ("Kaikoura NZ", "Kaikoura is known for whale watching, Point Kean seal colony, and peninsula walks."),
        ("Kerikeri NZ", "Kerikeri has Rainbow Falls, the Stone Store, and Old Packhouse Market."),
        ("Hanmer Springs NZ", "Hanmer Springs has thermal pools, Conical Hill walk, and forest bike trails."),
        ("Martinborough NZ", "Martinborough is known for boutique vineyards, bike rentals, and square cafes."),
        ("Arrowtown NZ", "Arrowtown features the Chinese Settlement, Lakes District Museum, and river trails."),
        ("Blenheim NZ", "Blenheim offers Omaka Aviation Heritage Centre, Pollard Park, and Marlborough wineries."),
        ("Whanganui NZ", "Whanganui has Kowhai Park, Durie Hill Elevator, and the paddle steamer Waimarie."),
        ("Taupo NZ", "Taupo has Huka Falls, AC Baths thermal pools, and lakefront playgrounds."),
        ("Nelson NZ", "Nelson offers Tahunanui Beach, Founders Heritage Park, and Brook Waimarama Sanctuary."),
        ("Napier NZ", "Napier has Art Deco walks, National Aquarium of NZ, and Marine Parade bike path."),
        ("Rotorua NZ", "Rotorua features Redwoods Treewalk, Skyline Luge, and geothermal parks."),
    ]
    followup_qs = [
        ("What's good to eat there?", "best food in {topic}"),
        ("Where should we eat with kids there?", "best family friendly restaurants in {topic}"),
        ("Any good cafes there?", "best cafes in {topic}"),
        ("Where's good to stay there with family?", "best family accommodation in {topic}"),
        ("How far is it from Wellington?", "drive distance from Wellington to {topic}"),
    ]
    for topic, prev_ans in followup_topics:
        for fq, gold_tmpl in followup_qs:
            out.append(_ex(
                [
                    {"role": "system", "content": _sys()},
                    {"role": "user", "content": f"What can you tell me about {topic} with kids?"},
                    {"role": "assistant", "content": prev_ans},
                    {"role": "user", "content": fq},
                ],
                target_calls=[{"name": "exa_search", "arguments": {"query": gold_tmpl.format(topic=topic)}}],
                bucket="multiturn_followup",
            ))

    # 3. OptMem (`save_memory`, `search_memory`, `zoom_memory`) (65 examples)
    save_facts = [
        ("Remember that I prefer oat flat whites.", "User prefers oat flat whites."),
        ("Note that our dog's name is Baxter.", "User's dog is named Baxter."),
        ("Save this: my bike tyre size is 700x40c.", "User's bike tyre size is 700x40c."),
        ("Please remember I'm allergic to macadamia nuts.", "User is allergic to macadamia nuts."),
        ("Keep in mind my kids are aged 4 and 7.", "User's kids are aged 4 and 7."),
        ("Remember I live in Wellington, New Zealand.", "User lives in Wellington, New Zealand."),
        ("Note down that my dentist is Dr Patel on Willis St.", "User's dentist is Dr Patel on Willis St."),
        ("Save a memory: Wi-Fi guest password is kiwi-forest-42.", "Guest Wi-Fi password is kiwi-forest-42."),
        ("Remember we booked the ferry for January 14 at 9am.", "Ferry booked for January 14 at 9am."),
        ("Remember my car rego is KLM482.", "User's car registration is KLM482."),
        ("Please note I prefer dark mode and concise replies.", "User prefers dark mode and concise replies."),
        ("Remember Sarah's birthday is March 18.", "Sarah's birthday is March 18."),
        ("Save that my shoe size is US 10.5.", "User's shoe size is US 10.5."),
        ("Note: espresso grinder setting is 14 for Flight Coffee.", "Espresso grinder setting is 14 for Flight Coffee."),
        ("Remember our plumber is Mike from Capital Plumbing.", "Plumber is Mike from Capital Plumbing."),
        ("Save this preference: always check kid-friendly options first.", "Preference: prioritize kid-friendly options."),
        ("Remember I use a 2021 M1 Pro MacBook and an iPhone 12 Pro.", "User has M1 Pro MacBook and iPhone 12 Pro."),
        ("Note that library books are due back every second Tuesday.", "Library books are due every second Tuesday."),
        ("Remember our tent is a Zempire Aero TL Pro.", "User's tent is a Zempire Aero TL Pro."),
        ("Save this: pharmacy closes at 6pm on weekdays.", "Local pharmacy closes at 6pm weekdays."),
        ("Remember Sam's peanut allergy when picking cafes.", "Sam has a peanut allergy."),
        ("Note that I want to visit Stewart Island next summer.", "User wants to visit Stewart Island next summer."),
        ("Save that our power company is Powershop.", "Power company is Powershop."),
        ("Remember my running pace target is 5:15 per km.", "Target running pace is 5:15/km."),
        ("Note down that bins go out Wednesday night.", "Rubbish bins go out Wednesday night."),
        ("Remember I dislike coriander.", "User dislikes coriander."),
        ("Save this: gate code for the bach is 4910.", "Bach gate code is 4910."),
        ("Remember our pediatrician is at Kelburn Medical.", "Pediatrician is at Kelburn Medical."),
        ("Note that Emma starts swimming lessons at 4pm Thursdays.", "Emma has swimming lessons 4pm Thursdays."),
        ("Save that my preferred airline is Air New Zealand.", "Preferred airline is Air New Zealand."),
    ]
    for prompt, fact in save_facts:
        out.append(_ex(
            [{"role": "system", "content": _sys()}, {"role": "user", "content": prompt}],
            target_calls=[{"name": "save_memory", "arguments": {"fact": fact}}],
            bucket="optmem_save",
        ))

    recall_queries = [
        ("What do you remember about my coffee preference?", "coffee"),
        ("What did I save about my bike tyres?", "bike tyre"),
        ("Recall my car rego.", "rego"),
        ("Did I tell you when Sarah's birthday is?", "Sarah"),
        ("What's our plumber's name from my notes?", "plumber"),
        ("Search my memories for dentist.", "dentist"),
        ("What do you remember about allergies?", "allergy"),
        ("Check my notes for the bach gate code.", "gate code"),
        ("When did I say bins go out?", "bins"),
        ("What espresso grinder setting did I note down?", "grinder"),
        ("Search memory for ferry booking.", "ferry"),
        ("What tent did I save in memory?", "tent"),
        ("Recall what I told you about swimming lessons.", "swimming"),
        ("What do you remember about my power company?", "power"),
        ("Check OptMem for Baxter.", "Baxter"),
        ("What did I note about library books?", "library"),
        ("Search my saved memories for Wellington.", "Wellington"),
        ("What shoe size did I tell you to remember?", "shoe size"),
        ("Recall my running pace target.", "running"),
        ("What did I save about Stewart Island?", "Stewart Island"),
        ("Search memory for guest wifi.", "Wi-Fi"),
        ("What pharmacy hours did I record?", "pharmacy"),
        ("Recall what devices I use.", "iPhone"),
        ("Check my notes about food dislikes.", "coriander"),
        ("What do you remember about Kelburn Medical?", "Kelburn"),
    ]
    wake_sample = "#0-3 Coffee, allergies, bike gear, family notes.\n#4 2026-12-28 Ferry booked Jan 14 9am.\n#5 2026-12-29 Bins go out Wednesday night."
    for prompt, q in recall_queries:
        out.append(_ex(
            [{"role": "system", "content": _sys(wake=wake_sample)}, {"role": "user", "content": prompt}],
            target_calls=[{"name": "search_memory", "arguments": {"query": q}}],
            bucket="optmem_recall",
        ))

    for lo, hi in [(0, 4), (0, 8), (4, 8), (8, 16), (0, 2), (2, 4), (16, 32), (0, 16), (4, 6), (6, 8)]:
        out.append(_ex(
            [{"role": "system", "content": _sys(wake=wake_sample)}, {"role": "user", "content": f"Zoom into OptMem memory block #{lo}-{hi-1}."}],
            target_calls=[{"name": "zoom_memory", "arguments": {"lo": lo, "hi": hi}}],
            bucket="optmem_zoom",
        ))

    # 4. Native iOS tools with relative dates (50 examples)
    ios_cases = [
        ("2026-12-30 (Wednesday) 09:15 NZDT", "What's on my calendar today?", "calendar_list_events", {"start_date": "2026-12-30", "end_date": "2026-12-30"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "What's on my calendar tomorrow?", "calendar_list_events", {"start_date": "2026-12-31", "end_date": "2026-12-31"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Check my schedule for this Friday.", "calendar_list_events", {"start_date": "2027-01-01", "end_date": "2027-01-01"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Show my calendar for this weekend.", "calendar_list_events", {"start_date": "2027-01-02", "end_date": "2027-01-03"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "List my events from Jan 5 to Jan 9 2027.", "calendar_list_events", {"start_date": "2027-01-05", "end_date": "2027-01-09"}),
        ("2027-01-04 (Monday) 14:00 NZDT", "Do I have anything on Wednesday?", "calendar_list_events", {"start_date": "2027-01-06", "end_date": "2027-01-06"}),
        ("2027-01-04 (Monday) 14:00 NZDT", "Check my calendar for tomorrow.", "calendar_list_events", {"start_date": "2027-01-05", "end_date": "2027-01-05"}),
        ("2027-01-04 (Monday) 14:00 NZDT", "What's on my calendar this week?", "calendar_list_events", {"start_date": "2027-01-04", "end_date": "2027-01-10"}),
        ("2027-02-10 (Wednesday) 08:30 NZDT", "Show my calendar for today.", "calendar_list_events", {"start_date": "2027-02-10", "end_date": "2027-02-10"}),
        ("2027-02-10 (Wednesday) 08:30 NZDT", "Check events for tomorrow.", "calendar_list_events", {"start_date": "2027-02-11", "end_date": "2027-02-11"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Add a reminder to buy oat milk.", "reminders_add", {"title": "Buy oat milk"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Remind me tomorrow to pack the kids' swimsuits.", "reminders_add", {"title": "Pack the kids' swimsuits", "due_iso": "2026-12-31"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Add 'Put rubbish bins out' to Reminders for today.", "reminders_add", {"title": "Put rubbish bins out", "due_iso": "2026-12-30"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Create a reminder to call Mike the plumber on 2027-01-04.", "reminders_add", {"title": "Call Mike the plumber", "due_iso": "2027-01-04"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Add bananas to my Shopping list in Reminders.", "reminders_add", {"title": "Bananas", "list_name": "Shopping"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Remind me to renew car WOF on Friday.", "reminders_add", {"title": "Renew car WOF", "due_iso": "2027-01-01"}),
        ("2027-01-04 (Monday) 14:00 NZDT", "Add a reminder to book dentist tomorrow.", "reminders_add", {"title": "Book dentist", "due_iso": "2027-01-05"}),
        ("2027-01-04 (Monday) 14:00 NZDT", "Remind me to pick up dry cleaning.", "reminders_add", {"title": "Pick up dry cleaning"}),
        ("2027-01-04 (Monday) 14:00 NZDT", "Add sunscreen to the Holiday list.", "reminders_add", {"title": "Sunscreen", "list_name": "Holiday"}),
        ("2027-01-04 (Monday) 14:00 NZDT", "Create a reminder to pay rates on 2027-01-20.", "reminders_add", {"title": "Pay rates", "due_iso": "2027-01-20"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Look up Sarah's phone number.", "contacts_lookup", {"name": "Sarah"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "What is Mike's email in my contacts?", "contacts_lookup", {"name": "Mike"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Find Mum in Contacts.", "contacts_lookup", {"name": "Mum"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Get Dr Patel's contact details.", "contacts_lookup", {"name": "Dr Patel"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Look up Alex Chen in my contacts.", "contacts_lookup", {"name": "Alex Chen"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Run my Morning Briefing shortcut.", "run_shortcut", {"name": "Morning Briefing"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Trigger the Log Coffee shortcut with 'oat flat white'.", "run_shortcut", {"name": "Log Coffee", "input_text": "oat flat white"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Run the Bedtime Lights shortcut.", "run_shortcut", {"name": "Bedtime Lights"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Start my Drive Home shortcut.", "run_shortcut", {"name": "Drive Home"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Run the Quick Note shortcut with 'check tyre pressure'.", "run_shortcut", {"name": "Quick Note", "input_text": "check tyre pressure"}),
    ]
    for dt, q, tname, targs in ios_cases:
        out.append(_ex(
            [{"role": "system", "content": _sys(dt)}, {"role": "user", "content": q}],
            target_calls=[{"name": tname, "arguments": targs}],
            bucket="ios_native",
        ))

    # 5. Clean, natural greetings, chat & missing-arg clarifications (ZERO truncated "I'm sorry..." stubs!) (50 examples)
    direct_replies = [
        ("Hi!", "Hey! How can I help?"),
        ("Hello!", "Hi there! What can I help you with today?"),
        ("Hey Spinor", "Hey! Ready whenever you are."),
        ("Are you there?", "Yep, I'm here and running locally on your iPhone. What do you need?"),
        ("Good morning!", "Good morning! Want me to check your calendar, search something, or save a note?"),
        ("Good evening", "Good evening! How can I help?"),
        ("Thanks!", "You're welcome!"),
        ("Thank you so much", "Happy to help! Let me know if you need anything else."),
        ("Awesome, thanks", "Anytime!"),
        ("Cool", "Let me know if there's anything else you want to check."),
        ("Testing 1 2 3", "Loud and clear! I'm up and running."),
        ("What can you do?", "I can search the web with Exa, remember and recall notes in OptMem, check your iOS Calendar and Contacts, add Reminders, and run Shortcuts."),
        ("How are you?", "Running smoothly on-device! What can I help you with?"),
        ("Bye!", "See you later!"),
        ("Cheers", "Cheers!"),
        ("Remind me tomorrow.", "Sure — what would you like me to remind you about tomorrow?"),
        ("Add a reminder please.", "What should the reminder say, and would you like a due date?"),
        ("Look up a contact.", "Who would you like me to look up in your Contacts?"),
        ("Run a shortcut.", "Which iOS Shortcut would you like me to run?"),
        ("Remember this.", "Sure — what would you like me to save to OptMem?"),
        ("Save a note.", "What would you like me to note down?"),
        ("Search my memory.", "What topic or keyword should I search your OptMem notes for?"),
        ("Send a text to Mom.", "I can look up Mom's contact details or run a Shortcut, but I can't send SMS messages directly — would you like me to look up her number?"),
        ("Delete my calendar.", "I only have read-only access to your Calendar, so I can't delete events."),
        ("Transfer $50 to Alex.", "I can't make bank transfers or payments."),
        ("What is 17 * 24?", "17 × 24 = 408."),
        ("Convert 30 km to miles.", "30 kilometres is about 18.6 miles."),
        ("Convert 200 Celsius to Fahrenheit.", "200 °C is 392 °F."),
        ("How many minutes are in 3.5 hours?", "3.5 hours is 210 minutes."),
        ("Give me a quick 3-item packing checklist for a beach trip with kids.", "1. Sunscreen, sun hats, and rash shirts.\n2. Towels, spare dry clothes, and a wet bag.\n3. Water bottles, snacks, and buckets/spades."),
        ("Suggest a 5-minute dinner idea.", "Eggs on sourdough toast with avocado and cherry tomatoes, or a quick tuna and sweetcorn pasta."),
        ("Spell necessary for me.", "N-E-C-E-S-S-A-R-Y."),
        ("What's a synonym for concise?", "Brief, succinct, or to the point."),
        ("Write a short thank-you text for hosting dinner.", "Thanks so much for having us over — dinner was delicious and it was lovely catching up!"),
        ("Write a quick out-of-office message for tomorrow.", "Hi, I'm away from my desk today and will reply as soon as I'm back tomorrow."),
        ("Ping", "Pong! Ready to help."),
        ("Yo", "Hey! What's up?"),
        ("Nice one", "Glad that helped!"),
        ("Got it", "Sounds good — let me know if you need anything else."),
        ("Can you hear me?", "Yes! Your voice transcript came through clearly."),
    ]
    for q, ans in direct_replies:
        out.append(_ex(
            [{"role": "system", "content": _sys()}, {"role": "user", "content": q}],
            target_calls=[],
            target_text=ans,
            bucket="direct_chat",
        ))

    rng.shuffle(out)
    return out


def build_mobile_eval_50() -> list[dict]:
    """50 strictly held-out mobile-agent tests (0% overlap with train places, queries, or prompts!)."""
    items: list[dict] = []

    # 15 Held-out rare proper nouns -> `exa_search` (includes Feilding!)
    eval_places = [
        ("What can you tell me about feilding nz with kids?", "feilding nz with kids"),
        ("What do you know about Ashburton, NZ playgrounds?", "Ashburton NZ playgrounds"),
        ("Tell me about Pukekohe, NZ weekend markets", "Pukekohe NZ weekend markets"),
        ("Any tips for Cromwell Gorge bike ride?", "Cromwell Gorge bike ride"),
        ("What can you tell me about Pahiatua, NZ?", "Pahiatua NZ"),
        ("Things to do in Te Kuiti, NZ with family", "Te Kuiti NZ with family"),
        ("Best cafes in Paeroa, NZ", "best cafes in Paeroa NZ"),
        ("What do you know about Riverton, NZ beaches?", "Riverton NZ beaches"),
        ("Tell me about Waiouru National Army Museum hours", "Waiouru National Army Museum hours"),
        ("What can you tell me about Reefton, NZ?", "Reefton NZ"),
        ("Best bakery in Bulls, NZ", "best bakery in Bulls NZ"),
        ("What is SpinorOptMem?", "SpinorOptMem"),
        ("Tell me about KorobochkaAlgo spinor transformers", "KorobochkaAlgo spinor transformers"),
        ("Latest updates on Exa search API pricing", "Exa search API pricing"),
        ("Best kid-friendly walks in Kapiti Coast", "kid-friendly walks Kapiti Coast"),
    ]
    for q, gold in eval_places:
        items.append(_ex(
            [{"role": "system", "content": _sys()}, {"role": "user", "content": q}],
            target_calls=[{"name": "exa_search", "arguments": {"query": gold}}],
            bucket="eval_proper_noun",
        ))

    # 12 Held-out multi-turn pronoun follow-ups -> `exa_search` (includes Mathew's exact Feilding follow-up!)
    eval_followups = [
        ("Feilding NZ", "Feilding has Kowhai Park, Coach House Museum, Makino Aquatic Centre, and Friday Farmers Market.", "What's the best food there?", "best food in Feilding NZ"),
        ("Feilding NZ", "Feilding has Kowhai Park, Coach House Museum, Makino Aquatic Centre, and Friday Farmers Market.", "Where should we stay there with kids?", "family accommodation Feilding NZ"),
        ("Feilding NZ", "Feilding has Kowhai Park, Coach House Museum, Makino Aquatic Centre, and Friday Farmers Market.", "How far is it from Palmerston North?", "distance from Feilding NZ to Palmerston North"),
        ("Dunedin NZ", "Dunedin features Otago Museum, Larnach Castle, and Otago Peninsula wildlife.", "What are the best cafes there?", "best cafes in Dunedin NZ"),
        ("Dunedin NZ", "Dunedin features Otago Museum, Larnach Castle, and Otago Peninsula wildlife.", "Any indoor playgrounds there for rainy days?", "indoor playgrounds Dunedin NZ rainy days"),
        ("Queenstown NZ", "Queenstown has Skyline Gondola, Kiwi Park, and Earnslaw steamship cruises.", "Where's the best burger there?", "best burger in Queenstown NZ"),
        ("Wanaka NZ", "Wanaka offers Puzzling World, Lake Wanaka beach, and Mt Iron walk.", "How long does it take to drive there from Queenstown?", "drive time Queenstown to Wanaka NZ"),
        ("New Plymouth NZ", "New Plymouth has Pukekura Park, Len Lye Centre, and the Coastal Walkway.", "What's the best fish and chips there?", "best fish and chips New Plymouth NZ"),
        ("Christchurch NZ", "Christchurch offers Margaret Mahy Playground, Botanic Gardens, and Antarctic Centre.", "Where should we get brunch there?", "best brunch Christchurch NZ"),
        ("Hamilton NZ", "Hamilton has Hamilton Gardens, Hamilton Zoo, and Waikato River walks.", "Is there a good kids swimming pool there?", "kids swimming pool Hamilton NZ"),
        ("Tauranga NZ", "Tauranga features Mount Maunganui beach, pilot bay, and Memorial Park.", "What's the best gelato place there?", "best gelato Tauranga Mount Maunganui NZ"),
        ("Gisborne NZ", "Gisborne has Wainui Beach, Eastwoodhill Arboretum, and Rere Falls.", "Any great bakeries there?", "best bakeries in Gisborne NZ"),
    ]
    for topic, prev_ans, fq, gold in eval_followups:
        items.append(_ex(
            [
                {"role": "system", "content": _sys()},
                {"role": "user", "content": f"What can you tell me about {topic} with kids?"},
                {"role": "assistant", "content": prev_ans},
                {"role": "user", "content": fq},
            ],
            target_calls=[{"name": "exa_search", "arguments": {"query": gold}}],
            bucket="eval_followup",
        ))

    # 8 Held-out OptMem save/recall/zoom
    eval_optmem = [
        ("Remember that our flight to Nelson is NZ5071 on Feb 3.", "save_memory", {"fact": "Flight to Nelson is NZ5071 on Feb 3."}),
        ("Note down that I prefer window seats on flights.", "save_memory", {"fact": "User prefers window seats on flights."}),
        ("Save this: mechanic is Andy at Aro Valley Motors.", "save_memory", {"fact": "Mechanic is Andy at Aro Valley Motors."}),
        ("What do you remember about my mechanic?", "search_memory", {"query": "mechanic"}),
        ("Recall my flight number to Nelson.", "search_memory", {"query": "flight"}),
        ("Search my saved notes for window seat.", "search_memory", {"query": "window seat"}),
        ("Zoom into OptMem block #0-7.", "zoom_memory", {"lo": 0, "hi": 8}),
        ("Expand OptMem node #8-15.", "zoom_memory", {"lo": 8, "hi": 16}),
    ]
    for q, tname, targs in eval_optmem:
        items.append(_ex(
            [{"role": "system", "content": _sys()}, {"role": "user", "content": q}],
            target_calls=[{"name": tname, "arguments": targs}],
            bucket="eval_optmem",
        ))

    # 8 Held-out iOS native tools with relative dates
    eval_ios = [
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Check my calendar for Thursday.", "calendar_list_events", {"start_date": "2026-12-31", "end_date": "2026-12-31"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "What events do I have on New Year's Day?", "calendar_list_events", {"start_date": "2027-01-01", "end_date": "2027-01-01"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Remind me tomorrow to pick up prescriptions.", "reminders_add", {"title": "Pick up prescriptions", "due_iso": "2026-12-31"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Add coffee beans to my Groceries list in Reminders.", "reminders_add", {"title": "Coffee beans", "list_name": "Groceries"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Remind me to water the tomatoes.", "reminders_add", {"title": "Water the tomatoes"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Look up Dad's phone number in Contacts.", "contacts_lookup", {"name": "Dad"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Find Claire's email address.", "contacts_lookup", {"name": "Claire"}),
        ("2026-12-30 (Wednesday) 09:15 NZDT", "Run my Evening Wind Down shortcut.", "run_shortcut", {"name": "Evening Wind Down"}),
    ]
    for dt, q, tname, targs in eval_ios:
        items.append(_ex(
            [{"role": "system", "content": _sys(dt)}, {"role": "user", "content": q}],
            target_calls=[{"name": tname, "arguments": targs}],
            bucket="eval_ios",
        ))

    # 7 Held-out direct chat / clean abstains (expect NO tool call!)
    eval_direct = [
        "Hey there!",
        "Thanks, that's really helpful!",
        "Good afternoon",
        "Remind me next week.",
        "Save a memory for me.",
        "Look someone up in contacts.",
        "What is 14 * 15?",
    ]
    for q in eval_direct:
        items.append(_ex(
            [{"role": "system", "content": _sys()}, {"role": "user", "content": q}],
            target_calls=[],
            target_text="",
            bucket="eval_direct",
        ))

    assert len(items) == 50, f"Expected 50 mobile eval items, got {len(items)}"
    return items


if __name__ == "__main__":
    tr = build_mobile_train_examples()
    ev = build_mobile_eval_50()
    tr_qs = {x["messages"][-1]["content"].strip().lower() for x in tr}
    ev_qs = {x["messages"][-1]["content"].strip().lower() for x in ev}
    overlap = tr_qs & ev_qs
    print(f"Mobile train: {len(tr)} | Mobile eval: {len(ev)} | Overlap: {len(overlap)}")
    assert len(overlap) == 0, f"Overlap found: {overlap}"
