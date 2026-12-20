"""Очистка и анализ продаж автомобилей Казахстана.

Запуск: python analysis.py INPUT.csv --output-dir results
"""
import argparse
from pathlib import Path
import re
import unicodedata

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MONTHS = dict(zip("январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь".split(), range(1, 13)))
COUNTRIES = {
    "Республика Казахстан": "KAZ", "Российская Федерация": "RUS", "Япония": "JPN",
    "Турция": "TUR", "Таиланд": "THA", "США": "USA", "Германия": "DEU",
    "UK": "GBR", "Китай": "CHN", "Узбекистан": "UZB", "Австрия": "AUT",
    "Швеция": "SWE", "Корея": "KOR", "Нидерланды": "NLD", "Испания": "ESP",
    "Польша": "POL", "Бельгия": "BEL", "Венгрия": "HUN", "Белоруссия": "BLR",
}
RENAME = {
    "Компания": "company", "Бренд": "brand", "Модель": "model",
    "Год выпуска": "model_year", "Страна-производитель": "country",
    "Вид топлива": "fuel", "Объём двиг, л,": "engine_l",
    "Коробка передач": "transmission", "Тип привода": "drive",
    "Регион": "region", "Количество": "quantity", "Цена, USD": "price_usd",
    "Продажа, USD": "sales_usd", "Область": "province",
    "Сегментация 2013": "segment_2013", "Класс 2013": "class_2013",
    "Сегментация Eng": "class_code",
}
DROP = ["Модификация", "Сегмент", "Наименование дилерского центра",
        "Тип клиента", "Форма расчета", "Локализация производства"]
COMPANIES = {
    "mercur auto": "Mercur Auto", "mercur autos": "Mercur Auto",
    "меркур авто": "Mercur Auto", "astana motors": "Astana Motors",
    "ravon motors kazakstan": "Ravon Motors Kazakhstan",
    "равон моторс казахстан": "Ravon Motors Kazakhstan",
    "автокапитал": "Autokapital", "autokapital": "Autokapital",
    "ммс рус": "MMC RUS", "mmc rus": "MMC RUS",
}


def tidy(value):
    """Убирает лишние пробелы, в том числе неразрывные."""
    if pd.isna(value):
        return None
    return " ".join(unicodedata.normalize("NFKC", str(value)).split()) or None


def key(value):
    return (tidy(value) or "").casefold()


def location(value):
    s = tidy(value)
    if not s:
        return None
    s = re.sub(r"^г\.\s*", "г. ", s, flags=re.I)
    return re.sub(r"(^|[\s-])([^\W\d_])", lambda m: m[1] + m[2].upper(), s.lower())


def transmission(value):
    s = key(value).translate(str.maketrans("атм", "atm"))
    if re.search(r"(^|\d|\s)(mt|m/t|mех|mкп|m$)", s):
        return "Механика"
    if re.search(r"at|a/t|автомат|aкп|cvt|amt|dsg|dct|pdk|tronic|powershift|редуктор", s):
        return "Автомат"
    if s in {"5m", "6m"}:
        return "Механика"
    if s in {"6a", "8a"}:
        return "Автомат"
    return None


def drive(value):
    s = key(value).translate(str.maketrans("х", "x"))
    s = re.sub(r"\s+", "", s)
    if s in {"4wd", "awd", "полный", "quattro", "4motion", "4x4"}:
        return "4WD"
    if s in {"2wd", "4x2", "4x2.2"}:
        return "2WD"
    if s in {"передний", "передний(ff)", "ff", "fwd"}:
        return "FWD"
    if s in {"задний", "rwd"}:
        return "RWD"
    return None


def engine(row):
    s = key(row["engine_l"])
    if not s or s in {"#н/д", "at", "mt", "0"} or "kwh" in s or "л.с." in s:
        return None
    match = re.match(r"^(\d+(?:[,.]\d+)?)", s)
    if not match:
        return None
    n = float(match[1].replace(",", "."))
    # У Niva повторяется 1,7 л, а ошибочные значения имеют вид 2,7–26,7.
    if key(row["brand"]) == "chevrolet" and key(row["model"]) == "niva" and n > 2:
        return 1.7
    # У электрического I-Pace мощность 400 л. с. не является объёмом.
    return n if 0 < n <= 20 else None


def clean(path):
    raw = pd.read_csv(path, sep=";", decimal=",", dtype=str, encoding="utf-8-sig")
    raw = raw.dropna(how="all")
    duplicates = int(raw.duplicated().sum())
    d = raw.drop_duplicates().copy()
    d = d.drop(columns=DROP).rename(columns=RENAME)
    for c in ["company", "brand", "model", "country", "fuel", "drive", "transmission",
              "engine_l", "region", "province", "segment_2013", "class_2013", "class_code"]:
        d[c] = d[c].map(tidy)
    d["company"] = d["company"].map(lambda x: COMPANIES.get(key(x), x))
    unknown_countries = set(d["country"].dropna()) - set(COUNTRIES)
    if unknown_countries:
        raise ValueError(f"Неизвестные страны: {unknown_countries}")
    d["country"] = d["country"].map(COUNTRIES)
    d["fuel"] = d["fuel"].map(lambda x: {"бензин": "F", "дизель": "D", "электро": "E",
                                      "электричество": "E", "гибрид": "HYB"}.get(key(x)))
    d["engine_l"] = d.apply(engine, axis=1)
    d["transmission"] = d["transmission"].map(transmission)
    d["drive"] = d["drive"].map(drive)
    for c in ["region", "province"]:
        d[c] = d[c].map(location)
    for c in ["model_year", "quantity", "price_usd", "sales_usd"]:
        if c == "model_year":
            d[c] = d[c].map(lambda x: re.sub(r"\s+", "", tidy(x) or "") or None)
        d[c] = pd.to_numeric(d[c].astype("string").str.replace(",", ".", regex=False), errors="coerce")
    d["model_year"] = d["model_year"].where(d["model_year"].between(1900, 2019)).astype("Int64")
    d["quantity"] = d["quantity"].astype("Int64")
    month = raw.loc[d.index, "Месяц"].map(lambda x: MONTHS.get(key(x)))
    year = pd.to_numeric(raw.loc[d.index, "Год"], errors="coerce")
    if month.isna().any() or year.isna().any():
        raise ValueError("Некорректный месяц или год продажи")
    d["sale_date"] = pd.to_datetime(dict(year=year, month=month, day=1)) + pd.offsets.MonthEnd(0)
    # Отсутствующая величина при нулевой сумме не подтверждает продажу.
    d["record_type"] = "sale"
    d.loc[d["quantity"].ge(20).fillna(False), "record_type"] = "bulk_sale"
    d.loc[d["quantity"].lt(0).fillna(False), "record_type"] = "return"
    d.loc[d["quantity"].isna() | d["quantity"].eq(0).fillna(False), "record_type"] = "unknown"
    for c in ["fuel", "transmission", "drive", "segment_2013", "class_2013", "record_type"]:
        d[c] = d[c].astype("category")
    columns = ["sale_date", "company", "brand", "model", "model_year", "country", "fuel",
               "engine_l", "transmission", "drive", "segment_2013", "class_2013", "class_code",
               "region", "province", "quantity", "price_usd", "sales_usd", "record_type"]
    return d[columns], {"raw_rows": len(raw), "duplicates": duplicates,
                        "raw_units": pd.to_numeric(raw["Количество"].str.replace(",", ".", regex=False), errors="coerce").sum()}


def analyze(d, audit, out):
    """Сводки используют количество машин, включая возвраты и оптовые партии."""
    out.mkdir(parents=True, exist_ok=True)
    known = d[d["quantity"].notna()].copy()
    merc = known[known["company"].eq("Mercur Auto")]
    def totals(x):
        units = int(x["quantity"].sum())
        sales = float(x["sales_usd"].sum())
        return {"units": units, "sales_usd": sales, "average_usd": sales / units if units else 0}
    def breakdown(col):
        market = known.groupby(col, observed=True, dropna=False).agg(
            units=("quantity", "sum"), sales_usd=("sales_usd", "sum"))
        dealer = merc.groupby(col, observed=True, dropna=False).agg(
            mercur_units=("quantity", "sum"), mercur_sales_usd=("sales_usd", "sum"))
        result = market.join(dealer).fillna(0)
        result["market_share"] = result["mercur_units"] / result["units"].replace(0, float("nan"))
        return result.sort_values("units", ascending=False)
    for col in ["brand", "model", "region", "province", "segment_2013", "class_2013",
                "fuel", "transmission", "drive", "sale_date"]:
        breakdown(col).to_csv(out / f"{col}.csv", encoding="utf-8-sig")
    summary = {"audit": audit, "market": totals(known), "mercur": totals(merc),
               "clean_rows": len(d), "missing": d.isna().sum().to_dict(),
               "market_types": known.groupby("record_type", observed=True)["quantity"].agg(["size", "sum"]).to_dict(),
               "mercur_types": merc.groupby("record_type", observed=True)["quantity"].agg(["size", "sum"]).to_dict()}
    import json
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    for ax, col, title in zip(axes.flat[:2], ["brand", "region"], ["Бренды", "Регионы"]):
        b = breakdown(col).head(8).iloc[::-1]
        ax.barh(b.index.astype(str), b["units"], color="#447c9b")
        ax.set_title(title + " · автомобилей")
    monthly = known.groupby("sale_date")["quantity"].sum()
    axes[1, 0].plot(monthly.index.strftime("%m.%Y"), monthly.values, marker="o", color="#447c9b")
    axes[1, 0].set_title("Продажи по месяцам")
    axes[1, 0].tick_params(axis="x", labelrotation=35)
    axes[1, 1].hist(known["price_usd"].clip(upper=100000), bins=30, color="#447c9b")
    axes[1, 1].set_title("Цены строк, USD (≥100 тыс. в последней группе)")
    fig.savefig(out / "market.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5), constrained_layout=True)
    axes[0, 0].hist(known["engine_l"].dropna(), bins=25, color="#447c9b")
    axes[0, 0].set_title("Объём двигателя, л")
    years = known.groupby("model_year")["quantity"].sum()
    axes[0, 1].bar(years.index.astype(int).astype(str), years.values, color="#447c9b")
    axes[0, 1].tick_params(axis="x", labelrotation=60)
    axes[0, 1].set_title("Год выпуска · автомобилей")
    for ax, col, title in zip(axes[1], ["fuel", "transmission"], ["Топливо", "Трансмиссия"]):
        counts = known.groupby(col, observed=True, dropna=False)["quantity"].sum()
        ax.bar(["Неизвестно" if pd.isna(x) else str(x) for x in counts.index], counts.values, color="#447c9b")
        ax.set_title(title + " · автомобилей")
    fig.savefig(out / "distributions.png", dpi=160)
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data, audit = clean(args.input)
    data.to_csv(args.output_dir / "clean_sales.csv", index=False, encoding="utf-8-sig", date_format="%Y-%m-%d")
    analyze(data, audit, args.output_dir / "eda")


if __name__ == "__main__":
    main()
