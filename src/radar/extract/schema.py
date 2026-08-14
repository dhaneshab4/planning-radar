"""What we pull out of a planning description, and why these fields.

The descriptions are applicant-written prose, and reading a few hundred of them
sets the design more than any amount of theorising would:

* **They are frequently clipped mid-sentence.** Real examples begin "of
  dwelling house and domestic garage on revised site boundaries" and end
  "demolition of outbuildings to the rear of the dwelling, demolition". The
  leading "Permission is sought" is often gone too. So every field must be
  optional and the extractor must never treat a fragment as a reason to fail.

* **The corpus is small domestic work, not landmark development.** Across
  501,895 applications: 233,818 mention a dwelling, 147,684 a storey, 109,472 a
  garage, 136,914 an extension — against 13,471 apartments and 97 data centres.
  A category set built around the interesting cases would put 80% of the
  corpus in "other". These categories are sized to the actual distribution.

The category taxonomy separates *what is being built* from *how it is being
done*. That split came from a measured failure: asked to categorise "Demolition
of existing single storey dwelling and construction of a 4 storey building
comprising 12 no. apartments", the teacher model answered `demolition` — which
is true but useless, since the development is an apartment block. Demolition,
retention and protected-structure status are therefore booleans that sit
alongside the category rather than competing with it for the same slot.

These fields do double duty: they are the plain-English answer to "what is
this?", and they are features for the refusal-risk model.
"""

from __future__ import annotations

import enum

from pydantic import BaseModel, Field, field_validator


class Category(enum.StrEnum):
    """Primary development type — what is principally being built or done.

    Exactly one applies. Where an application genuinely does two things, the
    larger or more permanent one wins, which is why the guidance in
    `CATEGORY_GUIDE` is part of the prompt rather than left to the model.
    """

    DWELLING_NEW = "dwelling_new"
    EXTENSION_ALTERATION = "extension_alteration"
    APARTMENTS_MULTI_UNIT = "apartments_multi_unit"
    AGRICULTURAL = "agricultural"
    COMMERCIAL = "commercial"
    INDUSTRIAL_LOGISTICS = "industrial_logistics"
    ENERGY_RENEWABLES = "energy_renewables"
    TELECOMS = "telecoms"
    CHANGE_OF_USE = "change_of_use"
    CIVIC_COMMUNITY = "civic_community"
    OTHER = "other"


#: Written into the teacher prompt. Ambiguity between `dwelling_new` and
#: `extension_alteration` is by far the most common confusion — a great many
#: applications are a house plus a garage plus site works — so those two carry
#: the most explicit guidance.
CATEGORY_GUIDE = {
    Category.DWELLING_NEW:
        "one or more new houses built from scratch, including the garage, "
        "driveway, wastewater treatment and site works that come with them",
    Category.EXTENSION_ALTERATION:
        "work to an existing building: extensions, conversions, attic "
        "conversions, garages, sheds, porches, boundary walls, renovations",
    Category.APARTMENTS_MULTI_UNIT:
        "apartments, duplexes or a multi-unit residential scheme",
    Category.AGRICULTURAL:
        "farm buildings, slatted sheds, slurry storage, glasshouses, "
        "agricultural entrances",
    Category.COMMERCIAL:
        "shops, offices, restaurants, pubs, hotels, filling stations, "
        "childcare, and signage for them",
    Category.INDUSTRIAL_LOGISTICS:
        "factories, warehouses, data centres, quarries, waste facilities",
    Category.ENERGY_RENEWABLES:
        "solar arrays, wind turbines, substations, grid connections",
    Category.TELECOMS: "masts, antennas, telecommunications structures",
    Category.CHANGE_OF_USE:
        "the use of an existing building changes, with little or no building work",
    Category.CIVIC_COMMUNITY:
        "schools, churches, health facilities, sports grounds, community halls, "
        "and public infrastructure such as roads and footpaths",
    Category.OTHER: "anything that fits none of the above",
}


class Extraction(BaseModel):
    """Structured facts drawn from one development description.

    Every field is optional or defaulted. A clipped description that mentions
    no storey count must yield `storeys=None`, not a guess — these values feed
    a model whose probabilities are shown to the public, and a fabricated
    storey count is indistinguishable from a real one once it is in a column.
    """

    category: Category = Field(
        description="The primary development type; exactly one."
    )
    involves_demolition: bool = Field(
        default=False,
        description="True if any existing structure is demolished, even partially.",
    )
    is_retention: bool = Field(
        default=False,
        description=(
            "True if permission is sought for something already built. "
            "Retention appears in 55,639 descriptions and is a materially "
            "different act from asking permission in advance."
        ),
    )
    protected_structure: bool = Field(
        default=False,
        description="True if the description flags a protected structure or ACA.",
    )
    storeys: int | None = Field(
        default=None, ge=0, le=60,
        description="Height in storeys of the principal building, if stated.",
    )
    dwelling_units: int | None = Field(
        default=None, ge=0, le=5000,
        description="Number of residential units created, if stated.",
    )

    @field_validator("storeys", "dwelling_units", mode="before")
    @classmethod
    def _blank_to_none(cls, v):
        """Models emit 0, "", "null" and "unknown" for absent numbers.

        Zero is the dangerous one: a real "0 storeys" is not a thing anyone
        writes, so a 0 here is the model declining to answer. Left as 0 it
        would read downstream as a measured value and drag every average down.
        """
        if v in ("", "null", "none", "unknown", "N/A", None):
            return None
        if isinstance(v, str):
            try:
                v = int(float(v.strip()))
            except ValueError:
                return None
        return None if v == 0 else v


#: JSON Schema handed to ollama's `format` parameter, which constrains decoding
#: so the model cannot emit unparseable output. Generated from the Pydantic
#: model so the contract cannot drift between the two.
def json_schema() -> dict:
    schema = Extraction.model_json_schema()
    # ollama honours `required`; without every key listed the model omits the
    # fields it is least sure about, which are exactly the ones worth having as
    # an explicit null.
    schema["required"] = list(Extraction.model_fields)
    return schema
