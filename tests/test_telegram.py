import unittest

from fsk.telegram import export_candidates, export_chats, looks_like_complaint, message_text

CHAT = {
    "name": "Shop chat",
    "type": "public_supergroup",
    "id": 42,
    "messages": [
        {"id": 1, "type": "service", "action": "join_group_by_link", "from_id": "user1"},
        {"id": 2, "type": "message", "date": "2026-11-02T10:00:00", "from_id": "user10",
         "text": "Тапсырыс әлі келмеді, қашан жеткізесіздер?"},
        {"id": 3, "type": "message", "date": "2026-11-02T10:05:00", "from_id": "user11",
         "text": ["Мне пришел ", {"type": "bold", "text": "не тот"}, " размер"]},
        {"id": 4, "type": "message", "date": "2026-11-02T10:06:00", "from_id": "user12",
         "text": "Спасибо, всё пришло быстро!"},
        {"id": 5, "type": "message", "date": "2026-11-02T10:07:00", "from_id": "channel99",
         "text": "Если заказ задерживается, пишите в поддержку"},
        {"id": 6, "type": "message", "date": "2026-11-02T10:08:00", "from_id": "user13",
         "forwarded_from": "Other", "text": "Посылка не пришла"},
        {"id": 7, "type": "message", "date": "2026-11-02T10:09:00", "from_id": "user14",
         "via_bot": "@somebot", "text": "Товар сломан"},
    ],
}


class TelegramTest(unittest.TestCase):
    def test_keywords(self):
        self.assertTrue(looks_like_complaint("Курьер кешігіп келді"))
        self.assertTrue(looks_like_complaint("Экран РАЗБИТ"))
        self.assertFalse(looks_like_complaint("Рахмет, бәрі жақсы"))

    def test_message_text(self):
        self.assertEqual(message_text(["a ", {"type": "link", "text": "b"}, " c"]), "a b c")
        self.assertEqual(message_text("plain"), "plain")

    def test_candidates(self):
        rows = export_candidates(CHAT, "2026-12-16")
        self.assertEqual([r["notes"] for r in rows], ["msg_id=2 date=2026-11-02", "msg_id=3 date=2026-11-02"])
        self.assertEqual(rows[1]["text"], "Мне пришел не тот размер")
        self.assertEqual(rows[0]["author"], "tg:user10")
        self.assertEqual(rows[0]["source_ref"], "telegram:Shop chat")

    def test_export_shapes(self):
        self.assertEqual(export_chats(CHAT), [CHAT])
        account = {"chats": {"list": [CHAT]}, "left_chats": {"list": [{"name": "old", "messages": []}]}}
        self.assertEqual([c["name"] for c in export_chats(account)], ["Shop chat", "old"])


if __name__ == "__main__":
    unittest.main()
