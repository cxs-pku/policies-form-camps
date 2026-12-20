"""Screen formal national AI policy records in the archived OECD.AI extract.

The screen covers national strategies, legislative acts, government regulation,
and trustworthy-AI frameworks published in the catalogue through 2024. It
checks whether linked official-domain sources respond. Link availability does
not establish that a document remains legally in force, and catalogue absence
does not code a country as a non-adopter.

Run from this folder with ``py -B codes/ai_policy_case_v2.py``.
"""
import csv
import json
import re
import unicodedata
import urllib.parse
from pathlib import Path

from simulation_v2 import ROOT, out, read, write

RAW = ROOT / "data" / "oecd_ai_policy_api_extract_v2.json"
POLICY_TYPES = {
    "National AI strategy": "Strategy",
    "Law/legislation/act (by legislative body)": "Legislation",
    "Regulation (by government authority)": "Regulation",
    "Principles/guidelines/frameworks for trustworthy AI": "Framework",
}
AI_TERMS = re.compile(r"\b(?:AI|artificial intelligence|machine learning)\b", re.I)
EXCLUDED_TITLE_TERMS = re.compile(
    r"\b(?:draft|proposal|proposed|consultation|inquiry)\b", re.I
)
SUBNATIONAL_TERMS = re.compile(
    r"\b(?:subnational\s*:|state of (?!the\b)|province of|provincial government|"
    r"provincial legislature|state government|state legislature|state parliament|"
    r"municipal government|municipal authority|city council|town council|"
    r"county government|county council|regional government|regional council|"
    r"district council|borough council)\b",
    re.I,
)
MULTINATIONAL_TERMS = re.compile(r"\bquad principles\b", re.I)
COUNTRY_ADMIN_UNITS = {
    "USA": ["Alabama", "Alaska", "Arizona", "Arkansas", "California", "Colorado",
            "Connecticut", "Delaware", "Florida", "Georgia", "Hawaii", "Idaho",
            "Illinois", "Indiana", "Iowa", "Kansas", "Kentucky", "Louisiana", "Maine",
            "Maryland", "Massachusetts", "Michigan", "Minnesota", "Mississippi", "Missouri",
            "Montana", "Nebraska", "Nevada", "New Hampshire", "New Jersey", "New Mexico",
            "New York", "North Carolina", "North Dakota", "Ohio", "Oklahoma", "Oregon",
            "Pennsylvania", "Rhode Island", "South Carolina", "South Dakota", "Tennessee",
            "Texas", "Utah", "Vermont", "Virginia", "Washington", "West Virginia",
            "Wisconsin", "Wyoming"],
    "CAN": ["Alberta", "British Columbia", "Manitoba", "New Brunswick",
            "Newfoundland and Labrador", "Northwest Territories", "Nova Scotia",
            "Nunavut", "Ontario", "Prince Edward Island", "Quebec",
            "Saskatchewan", "Yukon"],
    "AUS": ["Australian Capital Territory", "New South Wales", "Northern Territory",
            "Queensland", "South Australia", "Tasmania", "Victoria", "Western Australia"],
    "MEX": ["Aguascalientes", "Baja California", "Baja California Sur", "Campeche",
            "Chiapas", "Chihuahua", "Coahuila", "Colima", "Durango", "Guanajuato",
            "Guerrero", "Hidalgo", "Jalisco", "Mexico City", "Michoacán", "Morelos",
            "Nayarit", "Nuevo León", "Oaxaca", "Puebla", "Querétaro", "Quintana Roo",
            "San Luis Potosí", "Sinaloa", "Sonora", "Tabasco", "Tamaulipas", "Tlaxcala",
            "Veracruz", "Yucatán", "Zacatecas"],
    "BRA": ["Acre", "Alagoas", "Amapá", "Amazonas", "Bahia", "Ceará", "Distrito Federal",
            "Espírito Santo", "Goiás", "Maranhão", "Mato Grosso", "Mato Grosso do Sul",
            "Minas Gerais", "Paraíba", "Paraná", "Pernambuco", "Piauí",
            "Rio de Janeiro", "Rio Grande do Norte", "Rio Grande do Sul", "Rondônia",
            "Roraima", "Santa Catarina", "São Paulo", "Sergipe", "Tocantins"],
    "ARG": ["Buenos Aires", "Catamarca", "Chaco", "Chubut", "Córdoba", "Corrientes",
            "Entre Ríos", "Formosa", "Jujuy", "La Pampa", "La Rioja", "Mendoza", "Misiones",
            "Neuquén", "Río Negro", "Salta", "San Juan", "San Luis", "Santa Cruz",
            "Santa Fe", "Santiago del Estero", "Tierra del Fuego", "Tucumán"],
    "IND": ["Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
            "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand", "Karnataka",
            "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur", "Meghalaya", "Mizoram",
            "Nagaland", "Odisha", "Punjab", "Rajasthan", "Sikkim", "Tamil Nadu", "Telangana",
            "Tripura", "Uttar Pradesh", "Uttarakhand", "West Bengal", "Jammu and Kashmir"],
    "DEU": ["Baden-Württemberg", "Bavaria", "Berlin", "Brandenburg", "Bremen", "Hamburg",
            "Hesse", "Lower Saxony", "Mecklenburg-Vorpommern", "North Rhine-Westphalia",
            "Rhineland-Palatinate", "Saarland", "Saxony", "Saxony-Anhalt", "Schleswig-Holstein",
            "Thuringia"],
    "BEL": ["Flanders", "Wallonia", "Brussels-Capital Region"],
    "GBR": ["Scotland", "Northern Ireland", "Wales"],
}


def source_links(record):
    values = []
    def collect_urls(value):
        if not isinstance(value, str):
            return []
        return [match.rstrip(",;.)]") for match in
                re.findall(r"https?://[^\s<>\"']+", value)]

    values.extend(collect_urls(record.get("website")))
    source_files = record.get("sourceFiles") or []
    if isinstance(source_files, dict):
        source_files = [source_files]
    for source in source_files:
        if not isinstance(source, dict):
            continue
        if source.get("url"):
            values.extend(collect_urls(source["url"]))
        elif source.get("path"):
            values.extend(collect_urls("https://oecd.ai/" + source["path"].lstrip("/")))
    values.extend(
        url for value in record.get("relevantUrls") or []
        for url in collect_urls(value)
    )
    return list(dict.fromkeys(
        value.strip() for value in values
        if value and value.strip().startswith(("http://", "https://"))
    ))


def _record_text(record):
    values = []

    def collect(value):
        if isinstance(value, str):
            values.append(value)
        elif isinstance(value, dict):
            for nested in value.values():
                collect(nested)
        elif isinstance(value, (list, tuple)):
            for nested in value:
                collect(nested)

    for field in (
        "englishName", "originalName", "description", "overview",
        "responsibleOrganisation", "responsibleOrganisationSI",
        "responsibleOrganisationSILocation", "responsibleOrganisationSDLocation",
        "website", "sourceFiles", "relevantUrls",
    ):
        collect(record.get(field))
    return " ".join(values)


def normalize_scope_text(value):
    decomposed = unicodedata.normalize("NFKD", str(value or ""))
    ascii_text = "".join(character for character in decomposed
                         if not unicodedata.combining(character))
    return re.sub(r"\s+", " ", ascii_text).casefold()


def subnational_scope(record, links):
    title = " ".join((record.get("englishName") or "",
                      record.get("originalName") or ""))
    organizations = " ".join(str(record.get(field) or "") for field in (
        "responsibleOrganisation", "responsibleOrganisationSI",
        "responsibleOrganisationSILocation", "responsibleOrganisationSDLocation",
    ))
    locations = " ".join(str(record.get(field) or "") for field in (
        "responsibleOrganisationSILocation", "responsibleOrganisationSDLocation",
    ))
    website_host = urllib.parse.urlsplit(record.get("website") or "").hostname or ""
    identity_text = " ".join((title, organizations, locations))
    normalized = normalize_scope_text(identity_text)
    reasons = []
    country = record.get("gaiinCountry") or {}
    category = country.get("category") or ""
    if category and category != "Country":
        reasons.append("catalogue_geographic_category:" + category)
    if SUBNATIONAL_TERMS.search(normalized):
        reasons.append("subnational_jurisdiction_or_government_body")
    if re.search(r"\bstate of (?!the\b)|\bprovince of\b|\bsubnational\s*:", normalized):
        reasons.append("explicit_subnational_title_or_location")
    country_code = country.get("code", "")
    for place in COUNTRY_ADMIN_UNITS.get(country_code, ()):
        normalized_place = normalize_scope_text(place)
        pattern = rf"(?<![a-z]){re.escape(normalized_place)}(?![a-z])"
        if re.search(pattern, normalized):
            reasons.append("country_specific_subnational_place:" + place)
    if MULTINATIONAL_TERMS.search(normalize_scope_text(title)):
        return "multinational", "multinational_policy_initiative"
    host = website_host.lower()
    linked_hosts = [
        (urllib.parse.urlsplit(link).hostname or "").lower() for link in links
    ]
    if any(candidate.endswith(".nsw.gov.au") or candidate == "nsw.gov.au"
           for candidate in [host, *linked_hosts]):
        reasons.append("subnational_official_domain:New South Wales")
    if any(candidate.endswith(".ontario.ca") or candidate == "ontario.ca"
           for candidate in [host, *linked_hosts]):
        reasons.append("subnational_official_domain:Ontario")
    reasons = list(dict.fromkeys(reasons))
    return ("subnational" if reasons else "national_candidate",
            " | ".join(reasons))


def official_domain(url):
    host = (urllib.parse.urlsplit(url).hostname or "").lower().rstrip(".")
    endings = (
        ".gov", ".gov.uk", ".gov.au", ".gov.br", ".gov.cn", ".gov.in",
        ".gov.sg", ".gov.my", ".gov.ph", ".gov.za", ".govt.nz", ".govt.uk",
        ".gouv.fr", ".gouv.es", ".gouv.br", ".gouv.ma", ".go.jp", ".go.kr",
        ".go.id", ".go.th", ".gob.mx", ".gob.cl", ".gob.ar", ".gob.pe",
        ".gob.ec", ".gob.uy", ".gub.uy", ".europa.eu",
    )
    markers = (
        "government", "ministry", "minciencia", "mkm.ee", "digmin.dk",
        "agid.gov.it", "gov.si", "gov.pl", "regjeringen.no", "niti.gov.in",
        "news.chinhphu.vn", "cbddo.gov.tr", "bosa.belgium.be",
        "portugal.gov.pt", "public.lu", "admin.ch", "mpo.cz", "micitt.go.cr",
        "gov.ro", "lex.uz", "gov.rw", "gov.et", "gov.gh", "gov.bj",
        "gov.sn", "gov.mr", "gov.cu", "federalregister.gov",
        "legislatie.just.ro",
    )
    return host.endswith(endings) or any(marker in host for marker in markers)


def candidate_records(records):
    candidates = []
    audit = []
    for record in records:
        type_record = record.get("initiativeType") or {}
        initiative_type = (type_record.get("name", "") if isinstance(type_record, dict)
                           else str(type_record))
        country = record.get("gaiinCountry") or {}
        year = record.get("startYear")
        if (
            initiative_type not in POLICY_TYPES
            or record.get("editorialStatus") != "Published"
            or not country.get("code")
            or not year
            or int(year) > 2024
        ):
            continue

        title = record.get("englishName") or ""
        overview = record.get("overview") or ""
        title_and_overview = title + " " + overview
        links = source_links(record)
        ai_related = bool(AI_TERMS.search(title_and_overview))
        # Overview text can describe proposed actions within an adopted plan.
        # Use the catalogue status and initiative title for proposal screening.
        excluded_wording = bool(EXCLUDED_TITLE_TERMS.search(title))
        geographic_scope, subnational_reason = subnational_scope(record, links)
        proposed_status = record.get("status") == "Proposed or under development"
        candidate = {
            "record": record,
            "country": country,
            "catalogue_geographic_category": country.get("category", ""),
            "initiative_type": initiative_type,
            "type_label": POLICY_TYPES[initiative_type],
            "year": int(year),
            "title": title,
            "links": links,
            "ai_related": ai_related,
            "excluded_wording": excluded_wording,
            "geographic_scope": geographic_scope,
            "scope_exclusion_reason": subnational_reason,
            "proposed_status": proposed_status,
        }
        candidates.append(candidate)
    return candidates


def write_audit(candidates, checks):
    rows = []
    for item in candidates:
        official_links = [
            link for link in item["links"]
            if official_domain(link) and checks.get(link, (0, ""))[0] > 0
        ]
        passes = (
            item["ai_related"]
            and not item["excluded_wording"]
            and item["geographic_scope"] == "national_candidate"
            and not item["proposed_status"]
            and bool(official_links)
        )
        record = item["record"]
        country = item["country"]
        rows.append({
            "record_id": record.get("id"),
            "country_code": country.get("code"),
            "country_name": country.get("name"),
            "catalogue_geographic_category": item["catalogue_geographic_category"],
            "catalogue_start_year": item["year"],
            "initiative_type": item["initiative_type"],
            "type_label": item["type_label"],
            "catalogue_status": record.get("status"),
            "title": item["title"],
            "source_links": " | ".join(item["links"]),
            "official_domain_link_count": len([
                link for link in item["links"] if official_domain(link)
            ]),
            "reachable_official_domain_links": " | ".join(official_links),
            "ai_related_title_or_overview": int(item["ai_related"]),
            "draft_or_proposal_title_wording": int(item["excluded_wording"]),
            "geographic_scope": item["geographic_scope"],
            "scope_exclusion_reason": item["scope_exclusion_reason"],
            "excluded_by_scope": int(item["geographic_scope"] != "national_candidate"),
            "responsible_organisation": record.get("responsibleOrganisation", ""),
            "responsible_organisation_location": " | ".join(str(record.get(field) or "") for field in (
                "responsibleOrganisationSILocation", "responsibleOrganisationSDLocation",
            )),
            "binding_extent": record.get("extentBinding", ""),
            "source_content_independently_adjudicated": 0,
            "source_review_status": "catalogue_and_link_screen_only",
            "proposed_catalogue_status": int(item["proposed_status"]),
            "included_in_event_plot": int(passes),
            "screen_note": (
                "Official-domain link returned a response; document content, adoption instrument, and current legal status require source review"
                if official_links else
                "No reachable official-domain link in the screening check"
            ),
        })
    write(out("ai_policy_source_audit"), rows)
    return rows


def write_events(audit_rows):
    events = []
    for row in audit_rows:
        if not int(row["included_in_event_plot"]):
            continue
        events.append({
            "record_id": row["record_id"],
            "country_code": row["country_code"],
            "country_name": row["country_name"],
            "catalogue_start_year": row["catalogue_start_year"],
            "initiative_type": row["initiative_type"],
            "type_label": row["type_label"],
            "catalogue_status": row["catalogue_status"],
            "title": row["title"],
            "reachable_official_domain_links": row["reachable_official_domain_links"],
            "geographic_scope": row["geographic_scope"],
            "scope_exclusion_reason": row["scope_exclusion_reason"],
        })
    events.sort(key=lambda row: (
        int(row["catalogue_start_year"]), row["country_code"], row["type_label"]
    ))
    write(out("ai_policy_events"), events)
    return events


def write_coverage(candidates, events, audit_rows, retrieved_utc):
    rows = []
    for label in [*POLICY_TYPES.values(), "All screened types"]:
        candidate_subset = [
            row for row in candidates
            if label == "All screened types" or row["type_label"] == label
        ]
        event_subset = [
            row for row in events
            if label == "All screened types" or row["type_label"] == label
        ]
        selected_years = [int(row["catalogue_start_year"]) for row in event_subset]
        selected_countries = {row["country_code"] for row in event_subset}
        rows.append({
            "catalogue_extract_retrieved_utc": retrieved_utc,
            "policy_type": label,
            "published_country_level_candidates": len(candidate_subset),
            "retained_events_with_reachable_official_domain_link": len(event_subset),
            "countries_with_retained_event": len(selected_countries),
            "first_catalogue_start_year": min(selected_years) if selected_years else "",
            "last_catalogue_start_year": max(selected_years) if selected_years else "",
            "records_marked_active_in_catalogue": sum(
                row["catalogue_status"] == "Active" for row in event_subset
            ),
            "records_marked_complete_in_catalogue": sum(
                "complete" in row["catalogue_status"].lower() for row in event_subset
            ),
        })
    write(out("ai_policy_coverage"), rows)


def ai_policy_case():
    coded=ROOT/"data"/"coded_ai_sources_v2.csv"
    if RAW.is_file():
        payload=json.loads(RAW.read_text(encoding="utf-8"))
        candidates=candidate_records(payload["records"])
    else:
        # Use the derived screening fields, without the upstream catalogue narratives.
        candidates=[]
        for v in read(coded):
            rec={"id":int(v["record_id"]),"status":v["catalogue_status"],
                 "responsibleOrganisation":v["responsible_organisation"],"extentBinding":v["binding_extent"]}
            rec["responsibleOrganisationSILocation"],rec["responsibleOrganisationSDLocation"]=v["responsible_organisation_location"].split(" | ",1)
            candidates.append(dict(record=rec,country={"code":v["country_code"],"name":v["country_name"]},
              catalogue_geographic_category=v["catalogue_geographic_category"],initiative_type=v["initiative_type"],
              type_label=v["type_label"],year=int(v["catalogue_start_year"]),title=v["title"],
              links=v["source_links"].split(" | ") if v["source_links"] else [],
              ai_related=bool(int(v["ai_related_title_or_overview"])),excluded_wording=bool(int(v["draft_or_proposal_title_wording"])),
              geographic_scope=v["geographic_scope"],scope_exclusion_reason=v["scope_exclusion_reason"],
              proposed_status=bool(int(v["proposed_catalogue_status"]))))
        payload={"retrieved_utc":v["retrieved_utc"]}
        print('Using archived AI screening fields.',flush=True)
    urls = sorted({
        link for item in candidates for link in item["links"]
        if official_domain(link)
    })
    check_path = out("ai_policy_url_checks")
    cached_rows = read(check_path) if check_path.exists() else []
    checks = {
        row["url"]: (int(row["status"]), row["final_url_or_error"])
        for row in cached_rows
    }
    missing_urls = [url for url in urls if url not in checks]
    if missing_urls:
        raise FileNotFoundError("The archived link response table is incomplete.")
    audit_rows = write_audit(candidates, checks)
    if RAW.is_file():
        drop={"official_domain_link_count","reachable_official_domain_links","included_in_event_plot","screen_note","source_review_status","excluded_by_scope"}
        write(coded,[dict(retrieved_utc=payload["retrieved_utc"],**{key:v for key,v in row.items() if key not in drop}) for row in audit_rows])
    scope_exclusions = [
        row for row in audit_rows
        if row["geographic_scope"] != "national_candidate"
    ]
    nsw_records = [row for row in scope_exclusions if int(row["record_id"]) == 317]
    if not nsw_records:
        raise AssertionError("The archived NSW AI framework record was not found for scope review")
    if any(row["geographic_scope"] != "subnational" or
           int(row["included_in_event_plot"]) for row in nsw_records):
        raise AssertionError("A New South Wales policy record passed the national event screen")
    if any("subnational_place:Wales" in row["scope_exclusion_reason"]
           for row in nsw_records):
        raise AssertionError("New South Wales was incorrectly classified as Wales")
    write(out("ai_scope_checks"), [
        {"record_id": row["record_id"], "title": row["title"],
         "country_name": row["country_name"], "geographic_scope": row["geographic_scope"],
         "scope_exclusion_reason": row["scope_exclusion_reason"],
         "excluded_from_national_event_plot": int(row["included_in_event_plot"]) == 0}
        for row in scope_exclusions
    ])
    if any(int(row["included_in_event_plot"]) for row in scope_exclusions):
        raise AssertionError("A non-national OECD.AI record passed the national event screen")
    events = write_events(audit_rows)
    write_coverage(candidates, events, audit_rows, payload.get("retrieved_utc", ""))

    print(
        f"AI policy catalogue candidates={len(candidates)} "
        f"retained_events={len(events)} "
        f"countries={len({row['country_code'] for row in events})} "
        f"types={len({row['type_label'] for row in events})}",
        flush=True,
    )


if __name__ == "__main__":
    ai_policy_case()
