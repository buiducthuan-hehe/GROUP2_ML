"""Chuyển hai gói SpamAssassin Public Corpus thành CSV cho Project 1.

Chạy từ thư mục gốc repo: python -m project1_spam.prepare_dataset
Chỉ đọc file nén, KHÔNG giải nén ra đĩa hay chạy nội dung email.
"""
import csv
import tarfile
from html.parser import HTMLParser
from email import policy
from email.parser import BytesParser

from project1_spam.paths import RAW_DIR, SPAM_CSV

ARCHIVES = {
    "20030228_easy_ham.tar.bz2": "ham",
    "20030228_spam.tar.bz2": "spam",
}



class HTMLTextExtractor(HTMLParser):
    """Chuyển HTML thành văn bản, bỏ script/style và các phần không cần thiết."""

    SKIP_TAGS = {"script", "style", "head", "noscript", "svg"}
    SPACE_TAGS = {
        "p", "div", "br", "li", "tr", "td",
        "h1", "h2", "h3", "h4", "h5", "h6"
    }

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.skip_depth = 0

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP_TAGS:
            self.skip_depth += 1
        elif self.skip_depth == 0 and tag in self.SPACE_TAGS:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in self.SKIP_TAGS:
            self.skip_depth = max(0, self.skip_depth - 1)
        elif self.skip_depth == 0 and tag in self.SPACE_TAGS:
            self.parts.append(" ")

    def handle_data(self, data):
        if self.skip_depth == 0:
            self.parts.append(data)

    def get_text(self):
        return " ".join("".join(self.parts).split())


def decode_part(part):
    """Giải mã phần văn bản của email."""
    try:
        content = part.get_content()
        return content if isinstance(content, str) else ""
    except (LookupError, UnicodeError, ValueError, TypeError):
        raw = part.get_payload(decode=True)

        if raw is None:
            return ""

        charset = part.get_content_charset() or "utf-8"

        try:
            return raw.decode(charset, errors="replace")
        except LookupError:
            return raw.decode("utf-8", errors="replace")


def extract_plain_text(message):
    """
    Ưu tiên text/plain.
    Nếu không có, chuyển text/html thành văn bản.
    Không lấy tệp đính kèm.
    """
    plain_parts = []
    html_parts = []

    parts = message.walk() if message.is_multipart() else [message]

    for part in parts:
        if part.get_content_disposition() == "attachment":
            continue

        content_type = part.get_content_type()

        if content_type not in {"text/plain", "text/html"}:
            continue

        content = decode_part(part)

        if not content.strip():
            continue

        if content_type == "text/plain":
            plain_parts.append(content.strip())

        elif content_type == "text/html":
            parser = HTMLTextExtractor()
            parser.feed(content)
            parser.close()

            text = parser.get_text()

            if text:
                html_parts.append(text)

    if plain_parts:
        return "\n".join(plain_parts).strip()

    if html_parts:
        return "\n".join(html_parts).strip()

    return ""



def main():
    rows = []
    counts = {"ham": 0, "spam": 0}
    skipped = {"ham": 0, "spam": 0}
    for archive_name, label in ARCHIVES.items():
        path = RAW_DIR / "corpus_downloads" / archive_name
        if not path.is_file():
            raise FileNotFoundError(
                f"Không thấy {path}. Hãy di chuyển file nén vào đúng thư mục."
            )
        print(f"Đang xử lý {archive_name}...")
        with tarfile.open(path, mode="r:bz2") as archive:
            for member in archive:
                if not member.isfile():
                    continue
                # SpamAssassin đặt tên email bằng số; bỏ file quản trị như cmds/README.
                basename = member.name.rsplit("/", 1)[-1]
                if not basename or not basename[0].isdigit():
                    continue
                file_obj = archive.extractfile(member)
                if file_obj is None:
                    skipped[label] += 1
                    continue
                try:
                    message = BytesParser(policy=policy.default).parsebytes(file_obj.read())
                    body = extract_plain_text(message)
                except (ValueError, TypeError, UnicodeError, LookupError) as error:
                    skipped[label] += 1
                    print(f"Cảnh báo: bỏ qua một email không đọc được ({type(error).__name__}).")
                    continue
                if not body:
                    skipped[label] += 1
                    continue
                rows.append((body, label))
                counts[label] += 1

    if not rows or 0 in counts.values():
        raise ValueError("Chưa thu được email hợp lệ của cả hai nhãn; kiểm tra các tệp nén.")
    SPAM_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SPAM_CSV.open("w", newline="", encoding="utf-8-sig") as output:
        writer = csv.writer(output)
        writer.writerow(["text", "label"])
        writer.writerows(rows)
    print(f"Đã tạo: {SPAM_CSV}")
    print(f"Số email: {len(rows)} | ham: {counts['ham']} | spam: {counts['spam']}")
    print(f"Bỏ qua khi trích xuất: ham={skipped['ham']}; spam={skipped['spam']}")
    print(f"Tỷ lệ spam: {counts['spam'] / len(rows):.2%}")


if __name__ == "__main__":
    main()
