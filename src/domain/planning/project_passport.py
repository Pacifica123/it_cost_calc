"""Session-owned project description; does not silently change solver constraints."""
from dataclasses import dataclass
from math import isfinite
from typing import Any, Mapping


@dataclass(frozen=True, slots=True)
class ProjectPassport:
    organization: str = ""
    budget: float = 0.0
    target_client_seats: int = 0
    note: str = ""

    def __post_init__(self) -> None:
        if isinstance(self.budget, bool) or not isfinite(self.budget) or self.budget < 0:
            raise ValueError("Бюджет должен быть конечным неотрицательным числом.")
        if type(self.target_client_seats) is not int or self.target_client_seats < 0:
            raise ValueError("Число рабочих мест должно быть неотрицательным целым.")
        if not isinstance(self.organization, str) or not isinstance(self.note, str):
            raise ValueError("Организация и комментарий должны быть текстом.")

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "ProjectPassport":
        if not isinstance(data, Mapping):
            raise ValueError("Некорректный паспорт проекта.")
        return cls(organization=data.get("organization", ""), budget=data.get("budget", 0.0),
                   target_client_seats=data.get("target_client_seats", 0), note=data.get("note", ""))
