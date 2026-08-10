import numpy as np
import pandas as pd


SPENDING = ["RoomService", "FoodCourt", "ShoppingMall", "Spa", "VRDeck"]
BASE_NUMERIC = ["Age", *SPENDING]
BASE_CATEGORICAL = ["HomePlanet", "Destination", "CryoSleep", "VIP"]
CORE_NUMERIC = [
    "Age", *SPENDING, "Group", "GroupSize", "GroupPosition", "CabinNumber",
    "TotalSpend", "SpendCount",
]
CORE_CATEGORICAL = [*BASE_CATEGORICAL, "Deck", "Side"]


def fill_if_unique(values, keys):
    """Use a group value only when all its known values agree."""
    grouped = values.groupby(keys)
    return values.fillna(grouped.transform("first").where(grouped.transform("nunique").eq(1)))


def group_ids(passengers):
    return passengers["PassengerId"].str.split("_").str[0]


def build_features(passengers):
    """Build features from the unlabeled passenger manifest in row order."""
    data = passengers[BASE_NUMERIC + BASE_CATEGORICAL].copy()
    data[["Deck", "CabinNumber", "Side"]] = passengers["Cabin"].str.split("/", expand=True)
    data["CabinNumber"] = pd.to_numeric(data["CabinNumber"]).astype(float)
    data[["Group", "GroupPosition"]] = (
        passengers["PassengerId"].str.split("_", expand=True).astype(int)
    )
    group = data["Group"]
    surname = passengers["Name"].str.rsplit(n=1).str[-1]
    data["GroupSize"] = group.groupby(group).transform("size")
    data["SurnameSize"] = surname.groupby(surname).transform("size")
    data["FamilySize"] = surname.groupby([group, surname]).transform("size")
    data["MissingCabin"] = data["Deck"].isna().astype(int)
    data["MissingSpend"] = data[SPENDING].isna().sum(axis=1)

    data["HomePlanet"] = fill_if_unique(data["HomePlanet"], group)
    data["HomePlanet"] = fill_if_unique(data["HomePlanet"], surname)
    deck_planet = data["Deck"].map({"A": "Europa", "B": "Europa", "C": "Europa", "G": "Earth", "T": "Europa"})
    data["HomePlanet"] = data["HomePlanet"].fillna(deck_planet)
    for column in ["Destination", "Deck", "Side", "CabinNumber"]:
        data[column] = fill_if_unique(data[column], group)

    observed_spending = data[SPENDING].sum(axis=1, min_count=1)
    no_spending = data[SPENDING].eq(0).all(axis=1)
    data["CryoSleep"] = data["CryoSleep"].astype("boolean")
    data.loc[observed_spending.gt(0), "CryoSleep"] = False
    data.loc[data["CryoSleep"].isna() & no_spending & data["Age"].ge(13), "CryoSleep"] = True
    must_be_zero = data["CryoSleep"].eq(True).fillna(False) | data["Age"].lt(13)
    data.loc[must_be_zero, SPENDING] = data.loc[must_be_zero, SPENDING].fillna(0)

    for _, rows in data.groupby(["Deck", "Side"], dropna=True):
        known = rows.dropna(subset=["CabinNumber"]).groupby("Group")["CabinNumber"].median()
        missing = rows[rows["CabinNumber"].isna()]
        if len(known) >= 2 and not missing.empty:
            data.loc[missing.index, "CabinNumber"] = np.interp(missing["Group"], known.index, known)

    data["CabinSize"] = passengers["Cabin"].groupby(passengers["Cabin"]).transform("size")
    spend = data[SPENDING]
    data["TotalSpend"] = spend.sum(axis=1, min_count=1)
    data["SpendCount"] = spend.gt(0).sum(axis=1)
    data["HarmfulSpend"] = spend[["RoomService", "Spa", "VRDeck"]].sum(axis=1, min_count=1)
    data["OtherSpend"] = spend[["FoodCourt", "ShoppingMall"]].sum(axis=1, min_count=1)
    data["HarmfulShare"] = data["HarmfulSpend"] / data["TotalSpend"].replace(0, np.nan)

    for column in ["TotalSpend", "HarmfulSpend", "OtherSpend", "Age", *SPENDING]:
        values = data[column]
        grouped = values.groupby(group)
        others = grouped.count() - values.notna().astype(int)
        data[f"GroupOther{column}"] = (
            (grouped.transform("sum") - values.fillna(0)) / others.replace(0, np.nan)
        )

    sleeping = data["CryoSleep"].astype(float)
    data["GroupCryoCount"] = sleeping.groupby(group).transform("sum")
    data["GroupSpendCount"] = data["SpendCount"].gt(0).groupby(group).transform("sum")
    data["CabinPosition"] = data["CabinNumber"].groupby(data["Deck"]).rank(pct=True)
    data["DeckSide"] = data["Deck"] + "/" + data["Side"]
    data["PlanetDeck"] = data["HomePlanet"] + "/" + data["Deck"]

    categories = [*CORE_CATEGORICAL, "DeckSide", "PlanetDeck"]
    for column in categories:
        data[column] = data[column].astype("str").fillna("Unknown")
    return data
