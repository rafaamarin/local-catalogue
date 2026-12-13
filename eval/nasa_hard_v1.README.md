# NASA hard retrieval v1

**Frozen JSONL SHA-256**

`9ced74281a7ef4f5c126bf0bb76f77d2576a735df52e4dd23d785111ffd6f7e6`

The 75 questions in `nasa_hard_v1.jsonl` are in English. Each line is one UTF-8 JSON object, terminated by LF. The digest covers every byte including the final LF. Keep v1 unchanged and give any revision a new version.

| Type | Dev | Heldout | Total |
| --- | ---: | ---: | ---: |
| paraphrase-hard | 10 | 10 | 20 |
| multi-hop | 8 | 7 | 15 |
| figure | 7 | 8 | 15 |
| numeric | 6 | 6 | 12 |
| unanswerable | 7 | 6 | 13 |
| **Total** | **38** | **37** | **75** |

| Source | PDF pages | Dev | Heldout | Answerable items |
| --- | ---: | ---: | ---: | ---: |
| `hubblefocusgalaxies.pdf` | 45 | 10 | 9 | 19 |
| `hst_overview_fact_sheet.pdf` | 2 | 3 | 4 | 7 |
| `earth_at_night_508.pdf` | 200 | 18 | 18 | 36 |
| **Total** | **247** | **31** | **31** | **62** |

## Method

I used only these three PDFs, independently of the retrieval implementation. PyMuPDF 1.28.2 extracted each page with `page.get_text()`. Every citation is the PDF page index plus one, including covers and front matter. For example, the maps printed on page 121 of *Earth at Night* are on PDF page 137. The verifier pins the input files by SHA-256.

- **Evidence.** I printed and reviewed supporting passages for all 79 page references across 69 distinct document–page pairs. Numeric answers retain units and qualifiers. For derived values, the cited page supplies the operands and the answer shows the inputs. Thirteen multi-hop questions require two pages and two require three, always within one PDF.
- **Images.** I inspected page renders for all 15 figure questions, including 11 from *Earth at Night* and four from the Hubble PDFs. Each requires a visual detail beyond the caption, such as the positions of two labels, the color of a curve or a comparison between panels. Only these rows set `needs_image` to true. The snippets identify the figures. Check the renders for the visual evidence itself.
- **Negatives.** Each question has a related topic in the corpus but asks for a missing detail. I searched all 247 pages for the topic, requested property, aliases or units and reviewed the relevant contexts. For instance, *Earth at Night* p. 146 reports a pressure for Sandy, while pp. 142–145 discuss Michael without giving that storm's central pressure. Each negative uses `doc=null`, `gold_pages=[]`, `answer="NOT_IN_CORPUS"`, `needs_image=false` and a numeric placeholder of `0.0` for overlap.
- **Overlap.** Apply Unicode NFKC, remove soft hyphens and any following whitespace, collapse whitespace, lowercase and extract alphanumeric runs with the regular expression below. Keep tokens longer than three characters, including years, and exclude the fixed stop list. Count the question token occurrences found in the union of the cited pages' token sets and divide by the number of retained question tokens. The score uses unrounded division and only the PDF text layer, even for figures. The 20 paraphrases average 0.2314 and peak at 0.3000 against the 0.35 ceiling.
- **Freeze and split.** After finalizing the questions and labels, I ordered the questions by ascending SHA-256 of their exact UTF-8 text and numbered them from `hard-001` to `hard-075`. A single `random.Random(20261214)` shuffled each type's sorted IDs in the table order. The first IDs up to the dev count went to dev, and the rest to heldout. The split is by item, so both splits can reference a common page.

## Use and verification

Index only the PDFs. Send only `question` to the retriever. Tune on dev and reserve heldout for final scoring. For a strict multi-hop hit, require every gold page in the retrieved results with the right document. Evaluate abstentions separately and report image-dependent results separately for text-only systems.

Run this shell block in the directory containing the PDFs and JSONL. It checks the file hashes, schema, counts, page ranges, evidence anchors, exact overlaps and split. Set `AUDIT = True` to print the passages and the pages matching each negative search. Set `RENDER = True` to save the 15 visual pages as PNGs in this directory. Existing PNGs are protected by exclusive creation. The search patterns and passages support human review. They cannot establish semantic absence or judge the pixels automatically.

```bash
/workspace/local-catalogue/.venv/bin/python -B - <<'PY'
import json, random
from collections import Counter
from hashlib import sha256
from pathlib import Path
import pymupdf
import re, unicodedata
STOP = set("""about above after again against also among around because been before being
below between both could does doing down during each either else ever every few
from further have having here hers herself himself into itself just many more
most much must only other ours ourselves over same should some such than that
their theirs them themselves then there these they this those through under
until very what when where whether which while whom whose with would your
yours yourself yourselves""".split())
def clean(s):
    s = unicodedata.normalize("NFKC", s)
    s = re.sub(r"\u00ad\s*", "", s)
    return " ".join(s.split())
def words(s):
    return [w for w in re.findall(r"[^\W_]+", clean(s).lower())
            if len(w) > 3 and w not in STOP]
def overlap(question, pages):
    q = words(question)
    present = set().union(*(set(words(t)) for t in pages))
    return sum(w in present for w in q) / len(q)

AUDIT = False
RENDER = False
EXPECTED = "9ced74281a7ef4f5c126bf0bb76f77d2576a735df52e4dd23d785111ffd6f7e6"
SOURCES = {
    "hubblefocusgalaxies.pdf": (45, "80bd928ed4ac778067332353fba0dbca143cf5bf6c9ae040fe6c57426f895501"),
    "hst_overview_fact_sheet.pdf": (2, "2440009831defa78d7d54226a23c9ab7ca5380196fb4ea974fd5d6fa911c5ca8"),
    "earth_at_night_508.pdf": (200, "8e622ca8f6d1ba0cf809549bddfee69e6754c3a3480d151c1fb54baf49b09be0"),
}
FIELDS = set("id question doc gold_pages answer type needs_image overlap split".split())
QUOTAS = {
    "paraphrase-hard": (10, 10),
    "multi-hop": (8, 7),
    "figure": (7, 8),
    "numeric": (6, 6),
    "unanswerable": (7, 6),
}

def splits(items):
    rng = random.Random(20261214)
    result = {}
    for kind, (dev, held) in QUOTAS.items():
        ids = sorted(x["id"] for x in items if x["type"] == kind)
        assert len(ids) == dev + held
        rng.shuffle(ids)
        for j, key in enumerate(ids):
            result[key] = "dev" if j < dev else "heldout"
    return result

def snippets(t, spec):
    t = clean(t)
    for part in spec.split("|"):
        start, _, end = part.partition("..")
        s = t.lower().find(start.lower())
        if s < 0:
            raise ValueError(start)
        stop = s + len(start)
        if end:
            e = t.lower().find(end.lower(), stop)
            if e < 0:
                raise ValueError(end)
            yield t[s:e+len(end)]
        else:
            yield t[max(0,s-65):stop+80]

# In page order, one anchor expression per gold page.
# A pair separated by .. bounds a passage. | joins independent passages.
# For a negative, the two entries are regexes for the topic and requested detail.
GUIDE = {
    'hard-001': ['Storms are..transmission cables'],
    'hard-002': ['Astronauts F. Story..December 1993'],
    'hard-003': ['While the major..along its length'],
    'hard-004': ['hurricane michael|mexico beach|michael churns', 'pressure|millibar|hectopascal|\\bhpa\\b|\\bmb\\b'],
    'hard-005': ['This diagram..no absorption|Halo detected'],
    'hard-006': ['Parallel rows..water vapor'],
    'hard-007': ['gn[-‑– ]*z\\s*11|spectroscop', 'spectrograph|spectrometer|grism|wide field|wfc[- ]?3|stis\\b|origins spectro|near infrared camera'],
    'hard-008': ['relay satellite|high- ?gain antenna|wide-area network', 'downlink|bandwidth|bit ?rate|bits? per second|bps\\b|megabit|mb/s|\\bmbit|data rate|throughput'],
    'hard-009': ['large black circular area|The different colors..sodium bulbs'],
    'hard-010': ['per capita power..North Korea at 739'],
    'hard-011': ['more miles of roads..Interstate Highway System'],
    'hard-012': ['squid|fisheries|weekly captures|malvinas', 'tonnes|tonnage|metric tons|\\btons\\b|landings|total catch|catch weight|kilograms|kg\\b'],
    'hard-013': ['just as much sulfur..lacking stars'],
    'hard-014': ['While most massive galaxies..satellite galaxies'],
    'hard-015': ['April and October..burn scars'],
    'hard-016': ['The ash,..engine stalls', 'reroute air traffic..all four engines'],
    'hard-017': ['nepal|kathmandu|earthquake', 'after[- ]?shock|tremor|magnitud|seismic|richter|quake'],
    'hard-018': ['If the jets add..weakens the jets'],
    'hard-019': ['Red sprites are..20 to 30 kilometers'],
    'hard-020': ['no longer forming..in a disk instead|spinning more than twice'],
    'hard-021': ['\\bgain\\b|oversaturat', 'threshold|radiance|saturat|nanowatt|mw/|nw/|steradian|dynamic range'],
    'hard-022': ['2005 - 2014..2014 - 2015'],
    'hard-023': ['These six Hubble images..gravitational lensing'],
    'hard-024': ['The boats cluster..Falkland Islands'],
    'hard-025': ['storms like Maria|Number of Days..≥150'],
    'hard-026': ['January 12..solar panel eye'],
    'hard-027': ['cassegrain|secondary mirror|primary mirror', 'focal|f[- /]?ratio|f/\\d|effective length|plate scale'],
    'hard-028': ['smith cloud|sulfur', 'oxygen|solar abundance|metallicity|o/h|\\bo\\s*ii\\b'],
    'hard-029': ['the graphic on this page|incandescent and fluorescent'],
    'hard-030': ['speed of about..10 minutes'],
    'hard-031': ['Arc de Triomphe..Boulevard Périphérique'],
    'hard-032': ['closest quasar..Markarian 231|If only one..orbiting each other'],
    'hard-033': ['April and October 2012|Not every light..being observed'],
    'hard-034': ['dark area..observable lighting|Lucknow', 'The country’s rugged..lengthy outages'],
    'hard-035': ['China..Less Same More'],
    'hard-036': ['galaxy’s head..other clusters in the galaxy|bright pink glow'],
    'hard-037': ['Kapoho Bay..August 13, 2018'],
    'hard-038': ['Niger River Delta|hard to see where..both views'],
    'hard-039': ['December 10..October City'],
    'hard-040': ['irregularly shaped..clouds below', 'VIIRS thermal infrared..as the ground'],
    'hard-041': ['Egyptian capital..each year', 'Some of the poorest..the festivities'],
    'hard-042': ['94.5-inch-diameter..one-millionth of an inch'],
    'hard-043': ['1920 At..our own galaxy', 'until 1923..our galaxy'],
    'hard-044': ['hatteras|ocracoke|outer banks|transmission cable', 'utilit(y|ies)|co-?op(erative)?\\b|electric company|electricity provider|power compan|cape hatteras|electric membership'],
    'hard-045': ['turning a reaction wheel..the new target'],
    'hard-046': ['Up close..originally thought'],
    'hard-047': ['North of Elba..night of the photo'],
    'hard-048': ['\\bphat\\b|panchromatic hubble', 'f814|814w|magnitude|completeness|limiting flux'],
    'hard-049': ['angular diameter..86 miles', 'Hubble jitters..for this period'],
    'hard-050': ['markarian|binary black|double black', 'orbital|period|revolution|orb[iı]ting (one|each)|whirling|separation|semimajor'],
    'hard-051': ['Each VIIRS pixel..742 meters|higher spatial resolution..meters per pixel', 'ISS passes..same time each day'],
    'hard-052': ['twice their previous rate|linger..late swell of star birth'],
    'hard-053': ['Nicknamed Bedin..quiet ever since|globular cluster NGC 6752', 'less than 100 million..in earnest'],
    'hard-054': ['citizen scientist|most massive stars in..produce those elements', 'Andromeda’s halo is dark..called supernovas'],
    'hard-055': ['nikon|january 10, 2017', '\\biso\\b|film speed|shutter speed|f-stop|camera setting|exif'],
    'hard-056': ['The data were acquired..cloud-free composite'],
    'hard-057': ['near Mexico Beach..per-hour winds', 'Hurricane Michael knocked..Edison Electric Institute', 'stray light..thin clouds'],
    'hard-058': ['The secondary, in turn..their detectors'],
    'hard-059': ['evenly spaced..in the terrain'],
    'hard-060': ['Hurricane Maria struck|Even within San Juan..priority attention'],
    'hard-061': ['September 30..October 15, 2012'],
    'hard-062': ['Yellow Sea..20 km'],
    'hard-063': ['ancient white dwarfs|bulge formed before..central bulge', 'identified 16..individual stars'],
    'hard-064': ['gravitational forces..across the universe', 'closest quasar..Markarian 231|center of the disk is carved..one million years ago'],
    'hard-065': ['batter(y|ies)|solar array', 'battery chemistry|nickel|lithium|cadmium|ni[- ]?h2|metal hydride|electrolyte|lead[- ]acid|hydrogen'],
    'hard-066': ['Eagle Ford Shale, which..southern edge'],
    'hard-067': ['10,000 times more infrared..our galaxy does today'],
    'hard-068': ['galaxy on the left..spiral shape'],
    'hard-069': ['suggested the gas..gravitational tug-of-war', 'only 500 million..SPT0615-JD|less than 2,500..Small Magellanic Cloud', 'Existing about 400 million..(LMC)'],
    'hard-070': ['Parameter VIIRS OLS..Temporal resolution 12 h 12 h'],
    'hard-071': ['Commands and data..archiving'],
    'hard-072': ['Bakken shale..gas flaring', 'key source of black carbon|Levels of atmospheric..on the rise'],
    'hard-073': ['North of the city|two of the brighter..oil infrastructure', 'July 26, 2012..do not have a halo|Yucatan Peninsula'],
    'hard-074': ['Weighing about..school bus|four 100-pound..reorient the observatory'],
    'hard-075': ['Okanogan Complex Fire..26 residences'],
}

def verify(raw):
    assert sha256(raw).hexdigest() == EXPECTED, "JSONL digest mismatch"
    assert raw.endswith(b"\n") and b"\r" not in raw
    items = [json.loads(line) for line in raw.decode("utf-8").split("\n")[:-1]]
    assert len(items) == len(GUIDE) == 75
    assert len({x["question"].casefold() for x in items}) == 75
    hashes = [sha256(x["question"].encode("utf-8")).digest() for x in items]
    assert hashes == sorted(hashes)
    expected_split = splits(items)
    docs, pages = {}, {}
    for name, (count, digest) in SOURCES.items():
        data = Path(name).read_bytes()
        assert sha256(data).hexdigest() == digest, name
        doc = docs[name] = pymupdf.open(stream=data, filetype="pdf")
        assert len(doc) == count
        for p, page in enumerate(doc, 1):
            pages[name, p] = clean(page.get_text())

    refs, scores = [], []
    for i, x in enumerate(items, 1):
        key = f"hard-{i:03d}"
        assert set(x) == FIELDS and x["id"] == key, key
        assert x["split"] == expected_split[key], key
        for field in ("question", "answer"):
            assert type(x[field]) is str and x[field].strip(), key
        kind, name, gold = x["type"], x["doc"], x["gold_pages"]
        assert kind in QUOTAS and type(gold) is list, key
        assert x["needs_image"] is (kind == "figure"), key
        assert type(x["overlap"]) is float and 0 <= x["overlap"] <= 1, key
        if kind == "unanswerable":
            assert name is None and gold == [] and x["overlap"] == 0.0, key
            assert x["answer"] == "NOT_IN_CORPUS", key
            for label, pattern in zip(("topic", "detail"), GUIDE[key], strict=True):
                rx = re.compile(pattern, re.I)
                hits = [pair for pair, text in pages.items() if rx.search(text)]
                if label == "topic":
                    assert hits, key
                if AUDIT:
                    print(key, label, pattern, hits)
            continue
        assert name in SOURCES and x["answer"] != "NOT_IN_CORPUS", key
        assert all(type(p) is int and (name,p) in pages for p in gold), key
        assert gold and gold == sorted(set(gold)), key
        assert (len(gold) >= 2) == (kind == "multi-hop"), key
        src = [pages[name,p] for p in gold]
        score = overlap(x["question"], src)
        assert score == x["overlap"], key
        if kind == "paraphrase-hard":
            assert score <= 0.35, key
            scores.append(score)
        for p, t, anchor in zip(gold, src, GUIDE[key], strict=True):
            refs.append((name, p))
            evidence = " ... ".join(snippets(t, anchor))
            assert evidence, key
            if AUDIT:
                print(key, name, p, evidence)
            if RENDER and x["needs_image"]:
                pix = docs[name][p-1].get_pixmap(matrix=pymupdf.Matrix(2, 2))
                with Path(f"{key}-p{p}.png").open("xb") as out:
                    out.write(pix.tobytes("png"))
    for doc in docs.values():
        doc.close()
    assert len(refs) == 79 and len(set(refs)) == 69
    assert Counter(len(x["gold_pages"]) for x in items) == {0:13, 1:47, 2:13, 3:2}
    counts = Counter((x["type"], x["split"]) for x in items)
    for kind, n in QUOTAS.items():
        assert tuple(counts[kind, s] for s in ("dev", "heldout")) == n
        print(kind, "dev", n[0], "heldout", n[1])
    print("Paraphrase maximum", max(scores), "mean", sum(scores)/len(scores))
    print("Verified", len(items), "items,", len(refs), "page references,", EXPECTED)

verify(Path("nasa_hard_v1.jsonl").read_bytes())
PY
```
