import json
from typing import List, Tuple

from ...api import DatasetInfo, Paper, Role, Task
from .base import TextDatasetBase


class CLINC150(TextDatasetBase):
    """
    Queries to a task-driven dialog system, in the *full* version of the dataset.

    Contains 150 intents from 10 domains, and out-of-scope queries that belong to none of them. Each item is a
    tuple ``(text, target)`` of a :class:`str` and the integer class index, which is the position of the intent in
    :attr:`class_names`. Out-of-scope queries have the target ``-1``.

    The splits with in-scope queries are ``train`` (15,000 samples), ``val`` (3,000) and ``test`` (4,500). The
    out-of-scope queries are in ``oos_train`` (100), ``oos_val`` (100) and ``oos_test`` (1,000). To evaluate
    OOD detection, combine both:

    .. code-block:: python

        data_in = CLINC150(root="data", split="test", download=True)
        data_out = CLINC150(root="data", split="oos_test", download=True)
        dataset = data_in + data_out
    """

    info = DatasetInfo(
        task=Task.CLASSIFICATION,
        roles={Role.BENCHMARK},
        license="CC-BY-3.0",
        paper=Paper(
            title="An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction",
            venue="EMNLP",
            year=2019,
            url="https://aclanthology.org/D19-1131",
        ),
        homepage="https://github.com/clinc/oos-eval",
        ai_coded=True,
    )

    _file = (
        "https://raw.githubusercontent.com/clinc/oos-eval/"
        "828f8093932c8fe6ca7936c3d2e52903b1c523de/data/data_full.json",
        "clinc150_data_full.json",
        "30c29dc6ab78edf3b5dfa640be204cde",
    )
    resources = {
        "train": _file,
        "val": _file,
        "test": _file,
        "oos_train": _file,
        "oos_val": _file,
        "oos_test": _file,
    }
    #: names of the 150 intents in alphabetical order; a target is the index of its intent in this list
    class_names = [
        "accept_reservations",
        "account_blocked",
        "alarm",
        "application_status",
        "apr",
        "are_you_a_bot",
        "balance",
        "bill_balance",
        "bill_due",
        "book_flight",
        "book_hotel",
        "calculator",
        "calendar",
        "calendar_update",
        "calories",
        "cancel",
        "cancel_reservation",
        "car_rental",
        "card_declined",
        "carry_on",
        "change_accent",
        "change_ai_name",
        "change_language",
        "change_speed",
        "change_user_name",
        "change_volume",
        "confirm_reservation",
        "cook_time",
        "credit_limit",
        "credit_limit_change",
        "credit_score",
        "current_location",
        "damaged_card",
        "date",
        "definition",
        "direct_deposit",
        "directions",
        "distance",
        "do_you_have_pets",
        "exchange_rate",
        "expiration_date",
        "find_phone",
        "flight_status",
        "flip_coin",
        "food_last",
        "freeze_account",
        "fun_fact",
        "gas",
        "gas_type",
        "goodbye",
        "greeting",
        "how_busy",
        "how_old_are_you",
        "improve_credit_score",
        "income",
        "ingredient_substitution",
        "ingredients_list",
        "insurance",
        "insurance_change",
        "interest_rate",
        "international_fees",
        "international_visa",
        "jump_start",
        "last_maintenance",
        "lost_luggage",
        "make_call",
        "maybe",
        "meal_suggestion",
        "meaning_of_life",
        "measurement_conversion",
        "meeting_schedule",
        "min_payment",
        "mpg",
        "new_card",
        "next_holiday",
        "next_song",
        "no",
        "nutrition_info",
        "oil_change_how",
        "oil_change_when",
        "order",
        "order_checks",
        "order_status",
        "pay_bill",
        "payday",
        "pin_change",
        "play_music",
        "plug_type",
        "pto_balance",
        "pto_request",
        "pto_request_status",
        "pto_used",
        "recipe",
        "redeem_rewards",
        "reminder",
        "reminder_update",
        "repeat",
        "replacement_card_duration",
        "report_fraud",
        "report_lost_card",
        "reset_settings",
        "restaurant_reservation",
        "restaurant_reviews",
        "restaurant_suggestion",
        "rewards_balance",
        "roll_dice",
        "rollover_401k",
        "routing",
        "schedule_maintenance",
        "schedule_meeting",
        "share_location",
        "shopping_list",
        "shopping_list_update",
        "smart_home",
        "spelling",
        "spending_history",
        "sync_device",
        "taxes",
        "tell_joke",
        "text",
        "thank_you",
        "time",
        "timer",
        "timezone",
        "tire_change",
        "tire_pressure",
        "todo_list",
        "todo_list_update",
        "traffic",
        "transactions",
        "transfer",
        "translate",
        "travel_alert",
        "travel_notification",
        "travel_suggestion",
        "uber",
        "update_playlist",
        "user_name",
        "vaccines",
        "w2",
        "weather",
        "what_are_your_hobbies",
        "what_can_i_ask_you",
        "what_is_your_name",
        "what_song",
        "where_are_you_from",
        "whisper_mode",
        "who_do_you_work_for",
        "who_made_you",
        "yes",
    ]

    def _load_data(self, path: str) -> Tuple[List[str], List[int]]:
        with open(path, "r", encoding="utf8") as f:
            samples = json.load(f)[self.split]
        index = {name: i for i, name in enumerate(self.class_names)}
        index["oos"] = -1
        return [text for text, _ in samples], [index[intent] for _, intent in samples]
