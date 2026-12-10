"""Build eval/sentences.csv: 500 everyday Lingala sentences (no Bible text).

Categories: greetings, shopping, directions, numbers, family, time.
Hand-written sentences plus a few templates (numbers/prices/times are written with
digits so they also exercise the normalizer). Every row is marked
"needs native review": a native speaker should correct wording before the MOS test.
A stratified 50-sentence subset is flagged `heldout_asr=1` for ASR round-trip CER.
"""

from __future__ import annotations

import csv
import random
from pathlib import Path

from lingala_tts.lingala_text import normalize

QUOTA = {"greetings": 85, "shopping": 90, "directions": 80, "numbers": 85, "family": 80, "time": 80}

GREETINGS = """Mbote!|Mbote na yo.|Mbote na bino.|Ozali malamu?|Nazali malamu, matondi.|Bozali malamu?|Tozali malamu.
Sango nini?|Sango te, nazali malamu.|Olali malamu?|Nalali malamu, matondi.|Mokolo elamu!|Butu elamu.
Tokomonana lobi.|Tokomonana.|Kende malamu.|Tikala malamu.|Nkombo na yo nani?|Nkombo na ngai Jean.
Nkombo na ngai Marie.|Outi wapi?|Nauti Kinshasa.|Nauti Brazzaville.|Nasepeli komona yo.|Nasepeli mingi.
Matondi mingi.|Matondi mpo na lisalisi na yo.|Limbisa ngai.|Ezali likambo te.|Nabondeli yo.|Ee, ezali bongo.
Te, ezali bongo te.|Nayebi te.|Nayebi yango.|Nakoki koloba Lingala moke.|Olobaka Lingala?|Olobaka Falanse?
Loba malembe, nabondeli yo.|Zongela lisusu, nabondeli yo.|Nasosoli te.|Nasosoli malamu.|Ozali kosala nini?
Nazali kopema moke.|Boyei malamu!|Yaka, kota na ndako.|Fanda awa.|Olingi komela nini?|Olingi mai?
Ee, mai ya malili.|Nazali na nzala.|Nazali na mposa ya mai.|Nalembi mingi lelo.|Nazali malamu mingi lelo.
Mpasi te.|Okei wapi?|Nazali kokende na mosala.|Okozonga ntango nini?|Nakozonga na mpokwa.|Elongo na yo.
Bato ya ndako na yo bazali malamu?|Bato nyonso ya ndako bazali malamu.|Pesa ngai nimero na yo.|Nakobenga yo lobi.
Tindela ngai mesaje.|Ozali na ntango sikoyo?|Nazali na ntango te.|Zela ngai moke.|Tokende!|Esengo mingi.
Bonane malamu!|Mokolo ya mbotama elamu!|Nakanisaki yo.|Ozali kosala malamu.|Kokamwa te.|Mosala malamu!
Lia malamu!|Lala malamu.|Kolala malamu.|Tosepeli kozala na yo.|Nazali koyekola Lingala.|Lingala ezali kitoko.
Nakoyekola mingi.|Okoki kosalisa ngai?|Ee, nakoki kosalisa yo.|Likambo nini?|Nazali na motuna moko.
Tuna ngai.|Ozali moninga na ngai.|Banda lelo tozali baninga.|Nakozela yo.|Kobosana ngai te.
Nakobosana yo te.|Bopesa ngai nzela.|Botikala malamu.|Bokende malamu.|Kokende malamu.|Ozali mobange te!"""

SHOPPING = """Ntalo boni?|Yango ezali ntalo boni?|Ezali ntalo mingi.|Kitisa ntalo moke.|Okoki kokitisa ntalo?
Nakozwa yango.|Nalingi yango te.|Pesa ngai mibale.|Ozali na mbongo ya bosongi?|Nazali na mbongo moke te.
Nakofuta na telefone.|Zando efungwami lelo?|Zando ekangami lelo.|Bilei oyo ezali ya sika?|Mbisi oyo ekauki.
Tia yango na saki.|Pesa ngai saki moko.|Bateki batondi na zando lelo.|Sapato oyo ezali moke mpo na ngai.
Ozali na oyo ya monene?|Langi nini olingi?|Nalingi langi ya bule.|Langi ya motane ezali kitoko.
Elamba oyo ezali kitoko.|Nakomeka yango liboso.|Bozali na mampa ya sika?|Mampa esili.|Bakoya na yango lobi.
Magazini oyo efungwamaka ngonga boni?|Nakozonga lobi kosomba.|Ntalo ebakisami.|Ntalo ekiti lelo.
Nakosomba bilei ya poso mobimba.|Mama azali koteka makemba.|Ozali koteka nini?|Nazali koteka bilamba.
Mbongo na ngai esili.|Nakoki kofuta nsima?|Te, futa sikoyo.|Pesa ngai fakture.
Zongisa ngai mbongo na ngai.|Ezali malamu, nakozwa mibale.|Nalingi oyo ya moke.|Oyo eleki malamu.
Nzungu oyo ezali makasi?|Nalingi kosomba simu ya sika.|Batekaka nsoso wapi?|Mbuma oyo ekomi.
Malala oyo ezali sukali.|Pondu ya lelo ezali kitoko.|Bopesa ngai mai ya malili mibale.|Mungwa esili na ndako."""

ITEMS = [
    "mampa",
    "loso",
    "mbisi",
    "nsoso",
    "mai",
    "mafuta",
    "mungwa",
    "sukali",
    "ndunda",
    "makemba",
    "pondu",
    "fufu",
    "nyama",
    "bilamba",
    "sapato",
    "mbuma",
    "malala",
    "bitabe",
    "masangu",
    "kawa",
]

DIRECTIONS = """Nabungi nzela.|Nazali koluka lopitalo.|Ezali mosika?|Ezali mosika te.|Ezali penepene.|Kende liboso.
Kende semba.|Baluka na loboko ya mobali.|Baluka na loboko ya mwasi.|Zonga sima.|Ezali na ngambo mosusu ya nzela.
Ezali pembeni ya zando.|Ezali liboso ya kelasi.|Ezali sima ya eklezia.|Tambola miniti zomi.|Kamata taksi.
Kamata bisi oyo ekei na Matete.|Bisi oyo ekei wapi?|Motuka oyo ekei na Gombe?|Telema awa, nabondeli yo.
Tika ngai awa.|Tambwisa malembe.|Nzela oyo ekei na zando?|Lakisa ngai nzela ya kelasi.|Lakisa ngai na karte.
Ndako na ngai ezali sima ya lopitalo.|Tozali penepene ya ebale.|Nzela etondi na mituka.|Nzela ebebi mingi.
Tokokoma ntango nini?|Kende tii na suka ya nzela.|Kati na ndako ya liboso.|Na etaje ya mibale.
Mata na etaje.|Kita na nse.|Ekuke ezali na ngambo wana.|Nazali libanda, nazali kozela yo.|Nayei sikoyo.
Ozali wapi sikoyo?|Nazali na ndako.|Nazali na nzela.|Nakomi.|Nakomi penepene.|Tozali kotambola.
Taksi ezali ntalo boni tii na Gombe?|Pesa ngai adresi na yo.|Adresi ezali na telefone na ngai.
Kokatisa nzela awa te.|Keba na motuka!|Nzela ya ebale ezali wapi?|Esika ya kozwa bisi ezali wapi?"""

PLACES = [
    "zando",
    "lopitalo",
    "kelasi",
    "biro",
    "eklezia",
    "banki",
    "farmasi",
    "otele",
    "restora",
    "libongo",
    "esika ya bisi",
    "ndako ya leta",
    "posita",
    "stade",
    "aeroporo",
]

FAMILY = """Nazali na bana misato.|Libota na ngai ezali monene.|Tata na ngai azali monganga.|Mama na ngai azali molakisi.
Ndeko na ngai ya mobali afandi na Lubumbashi.|Leki na ngai ya mwasi azali na kelasi.|Yaya na ngai abali.
Koko na ngai azali mobange.|Mwana na ngai azali kolala.|Bana bazali kosakana libanda.|Mobali na ngai azali na mosala.
Mwasi na ngai azali kolamba.|Nalingi libota na ngai mingi.|Noko na ngai ayei kotala biso.
Koko na ngai ya mwasi afandi na mboka.|Tata akozonga na mpokwa.|Bana nyonso bakei na kelasi.|Ozali na bana?
Bana na yo bazali boni?|Ozali na bandeko boni?|Nazali mwana ya liboso.|Nazali mwana ya suka.
Mwana na ngai abotamaki mbula eleki.|Tokolia elongo na libota lobi.|Mama alambi madesu.|Tata alingaka koyoka nsango.
Leki na ngai alingaka mizike.|Bana balingaka kobina.|Yaya na ngai azali kotanga buku.|Mwana azali kolela.
Pesa mwana mai.|Bana, boya kolia!|Tokokende kotala koko lobi.|Libala na bango ezali poso ekoya.
Bazali kobongisa libala.|Mwana na ngai ya mobali azali kotambola sikoyo.|Mwana na ngai ya mwasi azali koloba mingi.
Ndeko na ngai azali kobela.|Akokende na lopitalo.|Tozali kozela mwana ya sika.|Libota mobimba esepeli.
Mobali na ngai alingi bana mingi.|Bana na biso bazali na kelasi ya liboso.|Tata na ngai abandaki mosala na ntongo."""

RELATIVES = [
    "Tata na ngai",
    "Mama na ngai",
    "Leki na ngai",
    "Yaya na ngai",
    "Koko na ngai",
    "Noko na ngai",
    "Mwana na ngai",
    "Mobali na ngai",
    "Mwasi na ngai",
    "Ndeko na ngai",
]
STATES = [
    "azali na ndako",
    "azali kosala",
    "azali kolala",
    "akei na zando",
    "akoya lobi",
    "azali na Kinshasa",
    "alingi kolia",
    "azali kopema",
]

TIME = """Ngonga boni?|Ngonga boni sikoyo?|Lelo ezali mokolo nini?|Lobi ezali eyenga.|Lobi eleki nazalaki na mosala.
Nakobima na ntongo makasi.|Tokolia na midi.|Nakozonga na mpokwa.|Na butu nalalaka noki.|Poso oyo nazali na mosala mingi.
Poso ekoya nakokende na mboka.|Oyei na retare.|Nayei noki.|Tokokende sikoyo.|Nakosala yango nsima.
Ntango ekoki.|Okoya ntango nini?|Mosala ebandaka ngonga boni?|Kelasi esilaka ngonga boni?|Ntango eleki noki.
Nazali na ntango mingi te.|Lelo moi ezali makasi.|Mbula ekobeta lelo.|Mbula ezali kobeta.|Na butu malili ezali.
Tokobanda lobi na ntongo.|Mokolo nyonso nalamukaka na ntongo.|Mokolo ya mposo tokopema.
Na eyenga tokendaka kotala libota.|Banda kala nayoki yo te.|Tozali na mikolo mibale ya kopema.|Ntango ya kolia ekoki.
Ntango ya kolala ekoki.|Lobi na ntongo makasi.|Lobi na mpokwa.|Lelo na butu.|Nakozela yo tii na midi.
Nzela eumeli mingi.|Kozela ntango molai te.|Mobu oyo eleki noki.|Bonane ekomi penepene.|Sanza ekoya nakobanda mosala."""

DAYS = [
    "mokolo ya yambo",
    "mokolo ya mibale",
    "mokolo ya misato",
    "mokolo ya minei",
    "mokolo ya mitano",
    "mposo",
    "eyenga",
]


def _split(block: str) -> list[str]:
    return [s.strip() for line in block.splitlines() for s in line.split("|") if s.strip()]


def build_candidates(rng: random.Random) -> dict[str, list[str]]:
    c = {
        "greetings": _split(GREETINGS),
        "shopping": _split(SHOPPING),
        "directions": _split(DIRECTIONS),
        "family": _split(FAMILY),
        "time": _split(TIME),
        "numbers": [],
    }
    for it in ITEMS:
        c["shopping"] += [
            f"Nalingi kosomba {it}.",
            f"{it.capitalize()} ezali ntalo boni?",
            f"Ozali na {it} lelo?",
        ]
    for pl in PLACES:
        c["directions"] += [
            f"{pl.capitalize()} ezali wapi?",
            f"Nakokende na {pl} lobi.",
            f"Lakisa ngai nzela ya {pl}.",
        ]
    for rel in RELATIVES:
        for st in rng.sample(STATES, 4):
            c["family"].append(f"{rel} {st}.")
    for d in DAYS:
        c["time"] += [f"Lelo ezali {d}.", f"Tokokutana {d}."]
    for h in range(1, 13):
        c["time"] += [f"Ezali ngonga {h}.", f"Tokokutana na {h}h30."]
    for h, m in [(7, 15), (8, 45), (9, 10), (10, 20), (11, 5), (12, 40), (6, 50), (5, 25)]:
        c["time"].append(f"Mosala ebandi na {h}h{m:02d}.")
    for n in [
        500,
        750,
        1000,
        1200,
        1500,
        2000,
        2500,
        3000,
        4500,
        5000,
        7500,
        10000,
        15000,
        20000,
        25000,
        50000,
    ]:
        c["numbers"].append(f"Ntalo ezali {n} FC.")
    for n in [1, 2, 5, 10, 15, 20, 50, 100]:
        c["numbers"].append(f"Ezali ${n}.")
    for n in rng.sample(range(2, 91), 18):
        c["numbers"].append(f"Azali na mibu {n}.")
    for n in range(2, 13):
        c["numbers"].append(f"Tozali bato {n}.")
    for n in rng.sample(range(15, 61), 10):
        c["numbers"].append(f"Kelasi ezali na bana {n}.")
    for n in [2, 3, 5, 10, 15, 20, 30, 45]:
        c["numbers"].append(f"Zela miniti {n}.")
    for food in ["loso", "sukali", "mbala", "nyama", "fufu"]:
        n = rng.randint(1, 5)
        c["numbers"].append(f"Pesa ngai kilo {n} ya {food}.")
    for y in [1985, 1998, 2001, 2010, 2019, 2024]:
        c["numbers"].append(f"Nabotamaki na mobu {y}.")
    for ph in ["0812345678", "0997654321", "0851122334", "0823344556", "0976655443"]:
        c["numbers"].append(f"Nimero na ngai ezali {ph}.")
    for a, b in [(2, 1), (3, 0), (1, 1), (4, 2), (0, 0)]:
        c["numbers"].append(f"Lisano esilaki {a} na {b}.")
    for n in [3, 7, 12, 25, 48, 101, 230]:
        c["numbers"].append(f"Ndako na ngai ezali na nimero {n}.")
    return c


def main() -> None:
    rng = random.Random(7)
    cands = build_candidates(rng)
    rows, seen = [], set()
    for cat, quota in QUOTA.items():
        pool = list(dict.fromkeys(cands[cat]))  # dedupe, keep order
        pool = [s for s in pool if normalize(s) not in seen]
        if len(pool) < quota:
            raise SystemExit(f"{cat}: only {len(pool)} candidates for quota {quota}")
        picked = rng.sample(pool, quota)
        for s in picked:
            seen.add(normalize(s))
            rows.append({"category": cat, "text": s})
    for i, r in enumerate(rows, 1):
        r["id"] = f"ev{i:03d}"
    held = set()
    for cat in QUOTA:
        ids = [r["id"] for r in rows if r["category"] == cat]
        held.update(rng.sample(ids, round(50 * len(ids) / 500)))
    rest = sorted(r["id"] for r in rows if r["id"] not in held)
    while len(held) < 50:
        held.add(rest.pop(rng.randrange(len(rest))))
    while len(held) > 50:
        held.remove(sorted(held)[-1])
    out = Path("eval/sentences.csv")
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "category", "text", "text_norm", "heldout_asr", "status"])
        for r in rows:
            w.writerow(
                [
                    r["id"],
                    r["category"],
                    r["text"],
                    normalize(r["text"]),
                    int(r["id"] in held),
                    "needs native review",
                ]
            )
    print(f"wrote {len(rows)} sentences ({len(held)} held out for ASR CER) -> {out}")


if __name__ == "__main__":
    main()
