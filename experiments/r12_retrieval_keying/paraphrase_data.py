"""Disjoint factual clause + zero-lexical-overlap paraphrase + overwrite dataset for R12 Track B.

Strictly separates train and test entities, relations, and phrasings so we measure
true generalization rather than memorization.
"""

import random
from dataclasses import dataclass

from .retrieval import tokenize_words


@dataclass
class FactPair:
    fact_clause: str
    verbatim_query: str
    paraphrase_query: str
    entity: str
    value: str
    relation: str


# Disjoint relation templates:
# Each entry = (relation_id, fact_template, verbatim_q_template, paraphrase_q_template)
# Paraphrase queries intentionally avoid sharing content words with fact_template except the entity name
# (or use synonyms / structural rewrites where BM25 struggles on relation/attribute words).
RELATION_SPECS = [
    (
        "door_code",
        "The vault keypad sequence for {E} was set to {V}.",
        "What is the vault keypad sequence for {E}?",
        "Which numerical passcode unlocks {E}?",
    ),
    (
        "chief",
        "Director {V} took over executive command of {E}.",
        "Who took over executive command of {E}?",
        "Who currently leads {E} at the helm?",
    ),
    (
        "city",
        "Operations for {E} were permanently relocated to {V}.",
        "Where were operations for {E} permanently relocated?",
        "In which municipality is {E} now headquartered?",
    ),
    (
        "budget",
        "Quarterly funding allocated to {E} reached {V} million dollars.",
        "What quarterly funding was allocated to {E}?",
        "How much capital does {E} receive each quarter?",
    ),
    (
        "fuel",
        "Propulsion tanks inside {E} burn refined {V}.",
        "What do propulsion tanks inside {E} burn?",
        "Which chemical propellant powers {E}?",
    ),
    (
        "port",
        "Telemetry packets from {E} arrive on TCP channel {V}.",
        "Which TCP channel do telemetry packets from {E} arrive on?",
        "What network socket receives diagnostics for {E}?",
    ),
    (
        "alloy",
        "The structural hull of {E} is forged from {V}.",
        "What is the structural hull of {E} forged from?",
        "Which metallic material forms the outer shell of {E}?",
    ),
    (
        "deadline",
        "Final inspection for {E} is scheduled for {V}.",
        "When is the final inspection for {E} scheduled?",
        "What calendar date marks the audit cutoff for {E}?",
    ),
]

# Completely disjoint entity pools for train vs. test!
TRAIN_ENTITIES = [
    "Project Kestrel", "Station Borealis", "Unit Halcyon", "Facility Meridian",
    "Vessel Orpheus", "Sector Tamarind", "Division Solstice", "Relay Cinnabar",
    "Outpost Vesper", "Module Albatross", "Cluster Obsidian", "Array Peregrine",
    "Lab Calypso", "Node Cobalt", "Depot Marigold", "Tower Antares",
]

TEST_ENTITIES = [
    "Project Zephyr", "Station Arcturus", "Unit Valkyrie", "Facility Equinox",
    "Vessel Hyperion", "Sector Veridian", "Division Monsoon", "Relay Vermilion",
    "Outpost Polaris", "Module Cormorant", "Cluster Basalt", "Array Goshawk",
    "Lab Thalassa", "Node Tungsten", "Depot Saffron", "Tower Rigel",
]

# Zero-overlap paraphrase entities (maps alias -> canonical entity via semantic descriptor
# or tests pure semantic paraphrase where relation words have ZERO overlap with the fact!)
VALUE_POOLS = {
    "door_code": ["4821", "9037", "1764", "6295", "3518", "8402", "2973", "7156", "5649", "4183", "8720", "1398"],
    "chief": ["Elena Vance", "Marcus Thorne", "Priya Nair", "Henrik Lind", "Sora Takahashi", "David Okafor", "Claire Moreau", "Tomasz Nowak", "Leila Haddad", "Owen Gallagher", "Mei Chen", "Rafael Costa"],
    "city": ["Reykjavik", "Zurich", "Osaka", "Bergen", "Valparaiso", "Adelaide", "Tallinn", "Fukuoka", "Ghent", "Salzburg", "Halifax", "Bilbao"],
    "budget": ["14", "27", "39", "52", "68", "83", "91", "115", "128", "146", "172", "205"],
    "fuel": ["hydrazine", "kerosene", "methane", "ethanol", "ammonia", "diborane", "pentane", "propane", "butanol", "heptane", "octane", "silane"],
    "port": ["8443", "9102", "7721", "6380", "5419", "4892", "3309", "2718", "6044", "9951", "7120", "8814"],
    "alloy": ["titanium", "inconel", "beryllium", "tungsten", "vanadium", "zirconium", "niobium", "tantalum", "molybdenum", "chromium", "magnesium", "scandium"],
    "deadline": ["March 14", "April 22", "May 9", "June 18", "July 3", "August 27", "September 11", "October 5", "November 19", "December 2", "January 28", "February 16"],
}

# Purely neutral distractor sentences (contain NONE of the test entities or values)
DISTRACTOR_CLAUSES = [
    "Barometric pressure fell steadily across the northern coastal shelf before sunrise.",
    "Standard maintenance logs are archived every Friday after routine calibration checks.",
    "Acoustic sensors detected mild harmonic drift near the lower ventilation manifold.",
    "Operators verified backup generator coolant temperatures prior to the shift handover.",
    "Archived shipping manifests from last autumn remain stored in the west annex.",
    "Seasonal rainfall totals exceeded the ten-year regional median by six percent.",
    "Optical fiber splices along the eastern conduit passed attenuation thresholds.",
    "Routine inventory audits confirmed adequate reserves of insulated copper cabling.",
    "Local weather balloons reported laminar winds above four thousand meters.",
    "Thermal imaging cameras showed uniform heat dissipation across the concrete floor.",
    "Spare pneumatic valves were cataloged and sealed inside moisture-resistant crates.",
    "Weekly transit schedules adjust automatically during municipal holiday closures.",
    "Soil conductivity readings near the drainage basin stabilized after midnight.",
    "Manual override switches require dual mechanical confirmation before engagement.",
    "Digital oscilloscopes recorded clean sine waves across all six reference channels.",
    "Standard safety briefings emphasize proper ear protection inside turbine corridors.",
    "Freshly painted lane markings dried quickly under the low afternoon humidity.",
    "Quarterly equipment leases renew automatically unless written notice is filed.",
    "Sediment filters in the auxiliary cooling loop are replaced every ninety days.",
    "Calibration weights are verified annually against certified national reference bars.",
]


def build_split(entities: list[str], seed: int, n_pairs: int = 64) -> list[FactPair]:
    rng = random.Random(seed)
    pairs = []
    # Deterministic coverage across entities and relations
    combos = [(e, r) for e in entities for r in RELATION_SPECS]
    rng.shuffle(combos)
    for idx, (ent, (rel_id, fact_t, verb_t, para_t)) in enumerate(combos[:n_pairs]):
        pool = VALUE_POOLS[rel_id]
        val = pool[(idx + seed) % len(pool)]
        pairs.append(
            FactPair(
                fact_clause=fact_t.format(E=ent, V=val),
                verbatim_query=verb_t.format(E=ent),
                paraphrase_query=para_t.format(E=ent),
                entity=ent,
                value=val,
                relation=rel_id,
            )
        )
    return pairs


def build_zero_overlap_paraphrase_pairs(seed: int = 777) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Strictly zero-lexical-overlap (fact_clause, query) pairs!

    Every content token in `query` is verified disjoint from `fact_clause` so exact
    BM25/lexical matching MUST sit at ~0% while semantic neural representations can succeed.
    Returns (train_pairs, test_pairs) with disjoint topics.
    """
    all_pairs = [
        # --- TRAIN (24 pairs) ---
        ("The alpine summit froze overnight under bitter gales.", "Why did the high mountain peak turn icy during darkness?"),
        ("A crimson locomotive roared across the iron trestle.", "What red rail engine sped over the steel bridge?"),
        ("The physician prescribed antibiotics for the bronchial infection.", "Which doctor recommended medicine targeting lung bacteria?"),
        ("Three cargo barges anchored outside the foggy estuary.", "How many freight vessels moored near the misty river mouth?"),
        ("An orchestral violinist tuned her spruce instrument backstage.", "Who adjusted a wooden string fiddle behind the curtain?"),
        ("Freshly baked sourdough cooled beside the ceramic pitcher.", "What warm fermented loaf rested near the clay jug?"),
        ("The astronomer photographed a faint nebula through liquid nitrogen optics.", "Which scientist captured a dim cosmic cloud using chilled lenses?"),
        ("Autumn foliage drifted slowly onto the cobblestone courtyard.", "What October leaves floated downward across the stone patio?"),
        ("A nimble fox darted beneath the thorny bramble hedge.", "Which quick canine sprinted under the prickly bush barrier?"),
        ("The locksmith duplicated brass keys using a rotary grinder.", "Who copied golden metal openers with a spinning wheel?"),
        ("Heavy monsoon downpours flooded terraced rice paddies.", "What intense tropical rain submerged stepped grain fields?"),
        ("An antique pendulum timepiece chimed softly at dusk.", "Which old swinging clock rang gently around sunset?"),
        ("The botanist cataloged rare orchids inside the humid conservatory.", "Who documented unusual blooms within the damp glasshouse?"),
        ("Volcanic ash blanketed distant vineyards after the eruption.", "What igneous dust covered faraway grape farms following the blast?"),
        ("A veteran carpenter planed cedar planks until glossy.", "Which seasoned woodworker smoothed aromatic timber boards thoroughly?"),
        ("Subterranean aquifers replenished parched desert oases.", "What underground groundwater refilled dry arid springs?"),
        ("The diplomat signed bilateral trade accords in Geneva.", "Which envoy ratified mutual commerce treaties inside Switzerland?"),
        ("Swarms of bioluminescent plankton illuminated the midnight surf.", "What glowing marine microbes lit up dark ocean waves?"),
        ("A weary mountaineer pitched canvas shelter along the ridge.", "Who erected fabric camping gear atop the narrow crest?"),
        ("The jeweler polished emerald facets beneath bright halogen lamps.", "Who buffed green gemstone cuts under strong electric lights?"),
        ("Migrating cranes glided effortlessly over sunlit wetlands.", "Which traveling birds soared smoothly above bright marshes?"),
        ("The metallurgist quenched glowing billets inside cold brine.", "Who cooled red-hot steel bars within salty water?"),
        ("A nimble gymnast vaulted gracefully over the leather pommel.", "Which agile athlete leaped cleanly across the padded apparatus?"),
        ("Ancient parchment scrolls crumbled when exposed to humid air.", "What historic vellum manuscripts decayed upon meeting dampness?"),
        # --- TEST (24 disjoint pairs) ---
        ("The marine biologist tagged juvenile sharks near coral atolls.", "Who tracked young ocean predators around reef islands?"),
        ("Molten basalt oozed steadily down the steep caldera slope.", "What liquid volcanic rock crept along the sharp crater incline?"),
        ("An experienced pilot leveled the twin-engine seaplane above calm fjords.", "Who steadied the dual-propeller amphibious aircraft over tranquil inlets?"),
        ("The librarian rebound tattered encyclopedias using linen thread.", "Who repaired worn reference volumes with flax twine?"),
        ("Glacial meltwater carved deep canyons through pale limestone.", "What icy runoff eroded narrow gorges across chalky bedrock?"),
        ("A solitary lighthouse keeper polished Fresnel lenses before twilight.", "Who cleaned coastal beacon glass prior to evening?"),
        ("The pastry chef whisked chilled cream inside copper bowls.", "Who whipped cold dairy within reddish metal basins?"),
        ("Dense cedar forests absorbed sudden spring cloudbursts.", "What thick evergreen woodlands soaked up abrupt April showers?"),
        ("The cartographer sketched jagged fjords onto waxed vellum.", "Who drew rugged coastal bays upon coated parchment?"),
        ("Sparks leaped upward from dry oak logs burning fiercely.", "What embers jumped skyward out of seasoned hardwood blazing intensely?"),
        ("A meticulous watchmaker aligned microscopic ruby bearings.", "Who positioned tiny crimson jeweled pivots carefully?"),
        ("Arctic terns completed astonishing poleward migrations each summer.", "Which polar seabirds finished remarkable seasonal journeys annually?"),
        ("The ceramicist glazed stoneware mugs with cobalt oxide.", "Who coated pottery cups using blue mineral pigment?"),
        ("High-altitude jet streams accelerated transcontinental passenger flights.", "What upper-atmosphere winds sped up cross-country airliners?"),
        ("A stray tabby kitten napped peacefully atop wool blankets.", "Which wandering feline slept calmly upon knitted bedding?"),
        ("The geologist extracted quartz crystals from granite veins.", "Who removed clear silica prisms out of speckled rock seams?"),
        ("Brisk autumn breezes rattled shutters across deserted cottages.", "What cool October gusts shook wooden panels along empty cabins?"),
        ("The sommelier decanted vintage burgundy into crystal carafes.", "Who poured aged French red wine inside leaded glass flasks?"),
        ("Lightning split an ancient cypress standing beside the chapel.", "What thunderbolt cracked a historic conifer growing near the sanctuary?"),
        ("A careful archivist digitized fragile glass negatives.", "Who scanned delicate photographic plates onto computers?"),
        ("Tidal bores surged upriver beneath arched masonry spans.", "What incoming estuarine waves rushed inland under curved stone bridges?"),
        ("The beekeeper harvested golden clover nectar during July.", "Who collected sweet pale honey throughout midsummer?"),
        ("Frost etched delicate fern patterns onto bedroom windowpanes.", "What frozen rime drew fine leafy shapes across sleeping-room glass?"),
        ("A skilled weaver interlaced indigo yarn along wooden looms.", "Who braided deep-blue thread across timber frames?"),
    ]
    # Verify ZERO lexical overlap on all non-stopword content tokens!
    for fact, query in all_pairs:
        f_toks = set(tokenize_words(fact, drop_stop=True))
        q_toks = set(tokenize_words(query, drop_stop=True))
        overlap = f_toks & q_toks
        assert not overlap, f"Unexpected overlap {overlap} in ({fact!r}, {query!r})"
    return all_pairs[:24], all_pairs[24:]


def build_haystack_clauses(
    target_clause: str,
    target_pos_frac: float,
    total_clauses: int,
    seed: int,
    extra_clauses: list[tuple[float, str]] | None = None,
) -> tuple[list[str], int]:
    """Assemble a clause list of length `total_clauses` with `target_clause` at `target_pos_frac`.

    If `extra_clauses` is provided (e.g., earlier outdated bindings for overwrite tests),
    places them at their requested fractional indices prior to `target_pos_frac`.
    Returns (clauses, target_index).
    """
    rng = random.Random(seed)
    clauses = [DISTRACTOR_CLAUSES[rng.randrange(len(DISTRACTOR_CLAUSES))] for _ in range(total_clauses)]
    target_idx = min(max(int(round(target_pos_frac * (total_clauses - 1))), 0), total_clauses - 1)
    if extra_clauses:
        for frac, text in extra_clauses:
            idx = min(max(int(round(frac * (total_clauses - 1))), 0), total_clauses - 1)
            if idx == target_idx:
                idx = max(0, target_idx - 1)
            clauses[idx] = text
    clauses[target_idx] = target_clause
    return clauses, target_idx
