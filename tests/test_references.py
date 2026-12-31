import unittest

from app.references import link_reference


def article(number, text="", source="a.pdf", **metadata):
    return {
        "source": source, "article": f"제{number}조", "chunk_id": f"{source}_{number}",
        "text": f"제{number}조(제목) {text}", **metadata,
    }


class ReferenceTest(unittest.TestCase):
    def test_append_at_most_three_in_parent_and_mention_order(self):
        ranked = [article(1, "제99조, 제7조 및 제6조"), article(2, "제6조와 제4조"),
                  article(3), article(4), article(5, "제8조 및 제9조"),
                  article(6), article(7), article(8), article(9)]
        final = link_reference(ranked, 5)
        self.assertEqual(final[:5], ranked[:5])
        self.assertEqual([c["article"] for c in final[5:]], ["제7조", "제6조", "제8조"])
        self.assertEqual(final[7]["reference"], {
            "from_chunk_id": "a.pdf_5", "text": "제8조", "vector_rank": 8,
        })
        self.assertFalse(any("reference" in c for c in ranked))

    def test_fifth_chunk_is_checked_but_appended_chunk_is_not(self):
        ranked = [article(i) for i in range(1, 5)] + [
            article(5, "제7조에 따른다."), article(6), article(7, "제6조에 따른다."),
        ]
        final = link_reference(ranked, 5)
        self.assertEqual(len(final), 6)
        self.assertEqual(final[-1]["article"], "제7조")

    def test_does_not_guess_ambiguous_external_or_existing_articles(self):
        for text in ("제1조", "제2조", "영 제3조", "법 제3조", "같은 법 제3조", "시행령 제3조", "민법 제3조",
                     "「외부법」 제3조", "「외부법」 제99조 및 제3조", "부칙 제3조"):
            with self.subTest(text=text):
                ranked = [article(1, text), article(2), article(3)]
                self.assertEqual(link_reference(ranked, 2), ranked[:2])
        ranked = [article(1, "제3조"), article(2), article(3, supplement="부칙")]
        self.assertEqual(link_reference(ranked, 2), ranked[:2])
        ranked.extend([article(3, paragraph="①"), article(3, paragraph="②")])
        self.assertEqual(link_reference(ranked, 2), ranked[:2])

    def test_specific_paragraph_and_item(self):
        ranked = [article(1, "제 3조의2\n제2항 제1호"), article(2),
                  article(3, "① 첫째\n1. 가\n② 둘째\n2. 나", article="제3조의2")]
        self.assertEqual(link_reference(ranked, 2), ranked[:2])
        ranked[2]["text"] += "\n1. 다"
        self.assertEqual(link_reference(ranked, 2)[2]["article"], "제3조의2")
        ranked = [article(1, "제3조제2항제1호"), article(2),
                  article(3, paragraph="①", item="1."), article(3, paragraph="②", item="1.")]
        self.assertEqual(link_reference(ranked, 2)[2]["reference"]["vector_rank"], 4)

    def test_explicit_document_and_defined_alias_override_same_article_number(self):
        for text in ("법 제3조", "「연구법」 제3조"):
            ranked = [article(4, text), article(2), article(3), article(3, source="b.pdf", document="연구법"),
                      article(1, '「연구법」(이하 "법"이라 한다)')]
            self.assertEqual(link_reference(ranked, 2)[2]["source"], "b.pdf")
