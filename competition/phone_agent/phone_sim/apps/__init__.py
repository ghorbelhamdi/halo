"""The simulated apps. All are fictional; packages live under org.simphone.*."""


def _registry():
    from .calculator import Calculator
    from .contacts import Contacts
    from .messages import Chat, Messages
    from .notes import Notes, Tasks
    from .settings import Settings
    from .shop import Shop
    return {"Messages": Messages, "Contacts": Contacts, "Settings": Settings, "Notes": Notes,
            "Calculator": Calculator, "Shop": Shop, "Tasks": Tasks, "Chat": Chat}


REGISTRY = _registry()
