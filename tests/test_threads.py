import unittest

from fsk.threads import addressed_brand, describe, join_lines, split_posts

# Made-up posts in the shape of text copied from a Threads search page.
PAGE = """Войти
"посылка"
user_one
5 дн.
Где моя посылка?
@qazpost
 уже две недели жду.
3
7
aru.k_99
06.12.2026
Тапсырыс әлі келмеді.

Ақшамды қайтарыңыз
Перевести
12
1,2 тыс.
shop.admin
Автор
3 ч.
Скидки на всё
"""


# The same kind of page pasted with its links kept, as some programs do.
PAGE_WITH_LINKS = """[user_one](https://www.threads.com/%40user_one)
[24.08.2026](https://www.threads.com/%40user_one/post/AAA111)
Шутка про очереди
1
/
2
[aru.k_99](https://www.threads.com/%40aru.k_99)
[казпочта](https://www.threads.com/search?q=x&serp_type=tags&tag_id=1)
[17 ч.](https://www.threads.com/%40aru.k_99/post/BBB-222)
Посылку вернули обратно, деньги за доставку не вернули!
plain.name_kz
[06.07.2026](https://www.threads.com/%40plain.name_kz/post/CCC333)
Третья неделя, пакет где-то катается.
[@janapost.kz](https://www.threads.com/%40janapost.kz)
 не отвечают
"""


# Two pages pasted into one file, each with the page header, a photo-only post,
# a mention link without @, and the suggested-accounts block and footer.
TWO_PAGES = """Сообщества
Другие ленты
[user_one](https://www.threads.com/@user_one)
[2 дн.](https://www.threads.com/@user_one/post/AAA111)
[some.bot](https://www.threads.com/@some.bot)
 объясни, где посылка
[photo_only](https://www.threads.com/@photo_only)
[21.11.2026](https://www.threads.com/@photo_only/post/BBB222)

[last_user](https://www.threads.com/@last_user)
[3 ч.](https://www.threads.com/@last_user/post/CCC333)
Третья неделя жду
Рекомендуемые подписки
[famous_cat](https://www.threads.com/@famous_cat)
Кот
372 подписчиков

* © 2026
* [Условия Threads](https://help.instagram.com/1)
Сообщества
Другие ленты
[next_page](https://www.threads.com/@next_page)
[5 дн.](https://www.threads.com/@next_page/post/DDD444)
Посылка пришла разбитой
Рекомендуемые подписки
[famous_cat](https://www.threads.com/@famous_cat)
Кот
"""


# A long post in two numbered parts, a reply to someone else, a lone part of a
# longer post, and a place link under a post.
PARTS = """[long_story](https://www.threads.com/@long_story)
[2 дн.](https://www.threads.com/@long_story/post/P1)
Заказала куртку, а пришли
1
/
2
[long_story](https://www.threads.com/@long_story)
[2 дн.](https://www.threads.com/@long_story/post/P2)
В ответ @long_story
носки. Верните деньги.
2
/
2
[replier](https://www.threads.com/@replier)
[1 дн.](https://www.threads.com/@replier/post/R1)
В ответ @long_story
У меня так же было
[cut_off](https://www.threads.com/@cut_off)
[5 ч.](https://www.threads.com/@cut_off/post/C1)
Начало длинной истории
1
/
3
[traveller](https://www.threads.com/@traveller)
[06.12.2026](https://www.threads.com/@traveller/post/T1)
Посылка доехала
[Paris, France](https://www.threads.com/search?location_id=1&q=Paris&serp_type=location_tag)
[2026.847](https://www.threads.com/@2026.847)
[18 ч.](https://www.threads.com/@2026.847/post/D1)
Ответ на недоступную публикацию
Кто заказывал велосипед?
[second_half](https://www.threads.com/@second_half)
[3 дн.](https://www.threads.com/@second_half/post/S2)
В ответ @second_half
Конец истории
2
/
2
"""


class SplitTest(unittest.TestCase):
    def test_parts_replies_and_places(self):
        posts = split_posts(PARTS)
        self.assertEqual([p["post_id"] for p in posts], ["P1+P2", "R1", "C1", "T1", "D1", "S2"])
        self.assertEqual((posts[4]["username"], posts[4]["text"]), ("2026.847", "Кто заказывал велосипед?"))
        self.assertEqual(describe(posts[4]), "a reply to another post")
        self.assertEqual(describe(posts[5]), "part 2 of 2: other parts are not in the copy")
        self.assertEqual(posts[0]["text"], "Заказала куртку, а пришли\nноски. Верните деньги.")
        self.assertEqual(posts[0]["part"], (1, 2, 2))
        self.assertEqual(describe(posts[0]), "parts 1-2 of 2, joined")
        self.assertEqual((posts[1]["text"], posts[1]["reply_to"]), ("У меня так же было", "long_story"))
        self.assertEqual(describe(posts[1]), "a reply to another post")
        self.assertEqual(describe(posts[2]), "counter 1 / 3: check whether the text goes on in a part not copied")
        self.assertEqual((posts[3]["text"], posts[3]["part"], describe(posts[3])), ("Посылка доехала", None, ""))

    def test_pages_with_suggestions(self):
        posts = split_posts(TWO_PAGES)
        self.assertEqual([p["post_id"] for p in posts], ["AAA111", "CCC333", "DDD444"])
        self.assertEqual(posts[0]["text"], "@some.bot объясни, где посылка")
        self.assertEqual(posts[1]["text"], "Третья неделя жду")
        self.assertEqual(posts[2]["text"], "Посылка пришла разбитой")

    def test_posts_with_links(self):
        posts = split_posts(PAGE_WITH_LINKS)
        self.assertEqual([p["username"] for p in posts], ["user_one", "aru.k_99", "plain.name_kz"])
        self.assertEqual([p["post_id"] for p in posts], ["AAA111", "BBB-222", "CCC333"])
        self.assertEqual([p["time"] for p in posts], ["24.08.2026", "17 ч.", "06.07.2026"])
        self.assertEqual(posts[0]["text"], "Шутка про очереди")
        self.assertEqual(posts[1]["text"], "Посылку вернули обратно, деньги за доставку не вернули!")
        self.assertEqual(posts[2]["text"], "Третья неделя, пакет где-то катается. @janapost.kz не отвечают")

    def test_posts(self):
        posts = split_posts(PAGE)
        self.assertEqual([p["username"] for p in posts], ["user_one", "aru.k_99", "shop.admin"])
        self.assertEqual([p["time"] for p in posts], ["5 дн.", "06.12.2026", "3 ч."])
        self.assertEqual(posts[0]["text"], "Где моя посылка? @qazpost уже две недели жду.")
        self.assertEqual(posts[1]["text"], "Тапсырыс әлі келмеді.\n\nАқшамды қайтарыңыз")  # blank line kept
        self.assertEqual(posts[2]["text"], "Скидки на всё")

    def test_nothing_to_split(self):
        self.assertEqual(split_posts("просто текст\nбез постов"), [])

    def test_join_lines(self):
        self.assertEqual(join_lines(["Привет", "@kaspi.kz", " где заказ?", "Вторая строка"]),
                         "Привет @kaspi.kz где заказ?\nВторая строка")

    def test_addressed_brand(self):
        self.assertEqual(addressed_brand("@aru_shop и @qazpost, где посылка"), "qazpost")
        self.assertEqual(addressed_brand("без адресата"), "")


if __name__ == "__main__":
    unittest.main()
