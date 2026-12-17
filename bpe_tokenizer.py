#   
  
import heapq  
import json  
import collections  
from pathlib import Path  
from typing import Iterable  
  
try:  
    import regex as re  # supports \p{L}, \p{N}  
    # GPT-4 style pre-tokenizer: case-insensitive contractions, digits in  
    # groups of <=3, newline-aware whitespace handling.  
    _PATTERN = (  
        r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}"""  
        r"""| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""  
    )  
except ImportError:  
    import re  
    # stdlib approximation (still Unicode-aware, unlike [A-Za-z])  
    _PATTERN = (  
        r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\w]?[^\W\d_]+|\d{1,3}"""  
        r"""| ?(?:[^\s\w]|_)+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""  
    )  
  
_SPLIT_RE = re.compile(_PATTERN)  
  
# ChatML-style defaults, handy for a conversational model  
DEFAULT_SPECIALS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|pad|>")  
  
  
class BPETokenizer:  
    """  
    Byte-level BPE tokenizer.  
  
    Vocab layout:  
      0..255            raw bytes  
      256..256+M-1      learned merges, in training order  
      256+M..           special tokens (last, so vocab_size is exact)  
    """  
  
    def __init__(self):  
        self.merges: dict[tuple[int, int], int] = {}   # (a, b) -> new_id (also the rank)  
        self.special_tokens: dict[str, int] = {}  
        self.vocab: dict[int, bytes] = {}  
        self.inv_vocab: dict[bytes, int] = {}  
        self._special_re = None  
        self._cache: dict[str, tuple[int, ...]] = {}  
        self._cache_max = 200_000  
  
    # ------------------------------------------------------------------ train  
    def train(  
        self,  
        texts: "str | Iterable[str]",  
        vocab_size: int = 16384,  
        special_tokens: Iterable[str] = DEFAULT_SPECIALS,  
        min_frequency: int = 2,  
        verbose: bool = True,  
    ):  
        """  
        vocab_size INCLUDES the special tokens, so it's the exact embedding  
        size your model needs. `texts` can be one string or an iterable of  
        strings (documents / conversations) so you don't need it all in RAM.  
        """  
        specials = list(dict.fromkeys(special_tokens))  
        num_merges = vocab_size - 256 - len(specials)  
        assert num_merges >= 0, "vocab_size too small for bytes + special tokens"  
  
        if isinstance(texts, str):  
            texts = [texts]  
  
        # 1) pre-tokenize, never letting special-token strings be learned  
        sp_re = self._make_special_re(specials)  
        word_freqs: collections.Counter = collections.Counter()  
        for t in texts:  
            pieces = sp_re.split(t) if sp_re else [t]  
            for p in pieces:  
                if p and not (sp_re and p in specials):  
                    word_freqs.update(_SPLIT_RE.findall(p))  
  
        words = list(word_freqs)  
        freqs = [word_freqs[w] for w in words]  
        seqs = [list(w.encode("utf-8")) for w in words]  
  
        # 2) initial pair stats + inverted index pair -> words containing it  
        pair_counts: dict[tuple[int, int], int] = collections.defaultdict(int)  
        where: dict[tuple[int, int], set[int]] = collections.defaultdict(set)  
        for wi, ids in enumerate(seqs):  
            f = freqs[wi]  
            for p in zip(ids, ids[1:]):  
                pair_counts[p] += f  
                where[p].add(wi)  
  
        # max-heap with lazy invalidation; ties broken by smallest pair (deterministic)  
        heap = [(-c, p) for p, c in pair_counts.items()]  
        heapq.heapify(heap)  
  
        merges: dict[tuple[int, int], int] = {}  
        next_id = 256  
        while len(merges) < num_merges:  
            best = None  
            while heap:  
                negc, p = heapq.heappop(heap)  
                c = pair_counts.get(p, 0)  
                if c <= 0:  
                    continue  
                if c != -negc:  
                    heapq.heappush(heap, (-c, p))  
                    continue  
                best = (p, c)  
                break  
            if best is None:  
                if verbose:  
                    print("[BPE] no more pairs to merge; stopping early")  
                break  
            (a, b), count = best  
            if count < min_frequency:  
                if verbose:  
                    print(f"[BPE] best pair freq {count} < {min_frequency}; stopping early")  
                break  
  
            new_id = next_id  
            next_id += 1  
            merges[(a, b)] = new_id  
  
            # 3) only touch words that actually contain the pair  
            changed: set[tuple[int, int]] = set()  
            for wi in where.pop((a, b), ()):  
                ids = seqs[wi]  
                n = len(ids)  
                out = []  
                i = 0  
                hit = False  
                while i < n:  
                    if i < n - 1 and ids[i] == a and ids[i + 1] == b:  
                        out.append(new_id)  
                        i += 2  
                        hit = True  
                    else:  
                        out.append(ids[i])  
                        i += 1  
                if not hit:  # stale index entry  
                    continue  
                f = freqs[wi]  
                for p in zip(ids, ids[1:]):  
                    pair_counts[p] -= f  
                for p in zip(out, out[1:]):  
                    pair_counts[p] += f  
                    where[p].add(wi)  
                    changed.add(p)  
                seqs[wi] = out  
  
            for p in changed:  
                c = pair_counts[p]  
                if c > 0:  
                    heapq.heappush(heap, (-c, p))  
  
            if verbose and len(merges) % 500 == 0:  
                print(f"[BPE] merge {len(merges)}/{num_merges}  pair=({a},{b}) count={count}")  
  
        self.merges = merges  
        start = 256 + len(merges)  
        self.special_tokens = {tok: start + i for i, tok in enumerate(specials)}  
        self._build_vocab_tables()  
        if verbose:  
            print(f"[BPE] done. vocab_size={self.vocab_size} "  
                  f"({len(merges)} merges + {len(specials)} specials)")  
  
    # -------------------------------------------------------- vocab internals  
    @staticmethod  
    def _make_special_re(tokens):  
        if not tokens:  
            return None  
        alts = sorted(tokens, key=len, reverse=True)  
        return re.compile("(" + "|".join(map(re.escape, alts)) + ")")  
  
    def _build_vocab_tables(self):  
        self.vocab = {i: bytes([i]) for i in range(256)}  
        self.inv_vocab = {bytes([i]): i for i in range(256)}  
        for (a, b), new_id in self.merges.items():  
            merged = self.vocab[a] + self.vocab[b]  
            self.vocab[new_id] = merged  
            self.inv_vocab[merged] = new_id  
        for tok, tid in self.special_tokens.items():  
            b = tok.encode("utf-8")  
            self.vocab[tid] = b  
            self.inv_vocab[b] = tid  
        self._special_re = self._make_special_re(list(self.special_tokens))  
        self._cache.clear()  
  
    def add_special_tokens(self, tokens: list[str]):  
        """Append specials to an existing vocab (new ids at the end)."""  
        if not self.vocab:  
            self._build_vocab_tables()  
        nxt = max(self.vocab) + 1  
        for tok in tokens:  
            if tok not in self.special_tokens:  
                self.special_tokens[tok] = nxt  
                nxt += 1  
        self._build_vocab_tables()  
  
    def token_id(self, token: str) -> int:  
        return self.special_tokens[token]  
  
    # ----------------------------------------------------------------- encode  
    def encode(self, text: str, allow_special: bool = True) -> list[int]:  
        """  
        allow_special=False treats things like '<|im_end|>' in the text as  
        ordinary text (use this for untrusted user input!).  
        """  
        if not self.vocab:  
            self._build_vocab_tables()  
  
        out: list[int] = []  
        if allow_special and self._special_re is not None:  
            chunks = self._special_re.split(text)  
        else:  
            chunks = [text]  
  
        for chunk in chunks:  
            if not chunk:  
                continue  
            if allow_special and chunk in self.special_tokens:  
                out.append(self.special_tokens[chunk])  
                continue  
            for word in _SPLIT_RE.findall(chunk):  
                out.extend(self._encode_word(word))  
        return out  
  
    def _encode_word(self, word: str) -> tuple[int, ...]:  
        cached = self._cache.get(word)  
        if cached is not None:  
            return cached  
  
        ids = list(word.encode("utf-8"))  
        merges = self.merges  
        inf = float("inf")  
        while len(ids) >= 2:  
            # lowest-rank (earliest-learned) adjacent pair  
            pair = min(zip(ids, ids[1:]), key=lambda p: merges.get(p, inf))  
            new_id = merges.get(pair)  
            if new_id is None:  
                break  
            a, b = pair  
            merged = []  
            i, n = 0, len(ids)  
            while i < n:  
                if i < n - 1 and ids[i] == a and ids[i + 1] == b:  
                    merged.append(new_id)  
                    i += 2  
                else:  
                    merged.append(ids[i])  
                    i += 1  
            ids = merged  
  
        result = tuple(ids)  
        if len(self._cache) >= self._cache_max:  
            self._cache.clear()  
        self._cache[word] = result  
        return result  
  
    # ------------------------------------------------------------------- chat  
    def encode_chat(self, messages: list[dict], add_generation_prompt: bool = False) -> list[int]:  
        """  
        ChatML-style formatting:  
          <|im_start|>role\\ncontent<|im_end|>\\n ...  
        Message contents are encoded with allow_special=False so users can't  
        inject control tokens. Requires <|im_start|>/<|im_end|> specials.  
        """  
        start, end = self.special_tokens["<|im_start|>"], self.special_tokens["<|im_end|>"]  
        out: list[int] = []  
        for m in messages:  
            out.append(start)  
            out.extend(self.encode(f"{m['role']}\n", allow_special=False))  
            out.extend(self.encode(m["content"], allow_special=False))  
            out.append(end)  
            out.extend(self.encode("\n", allow_special=False))  
        if add_generation_prompt:  
            out.append(start)  
            out.extend(self.encode("assistant\n", allow_special=False))  
        return out  
  
    # ----------------------------------------------------------------- decode  
    def decode(self, ids: list[int], errors: str = "replace", skip_special: bool = False) -> str:  
        if not self.vocab:  
            self._build_vocab_tables()  
        special_ids = set(self.special_tokens.values()) if skip_special else ()  
        parts = []  
        for i in ids:  
            if i in special_ids:  
                continue  
            tok = self.vocab.get(i)  
            if tok is None:  
                raise ValueError(f"unknown token id {i}")  
            parts.append(tok)  
        return b"".join(parts).decode("utf-8", errors=errors)  
  
    # ------------------------------------------------------------- save/load  
    def _to_dict(self) -> dict:  
        return {  
            "format": "bpe-v1",  
            "merges": [[a, b, nid] for (a, b), nid in self.merges.items()],  
            "special_tokens": self.special_tokens,  
            "pattern": _PATTERN,  
        }  
  
    @classmethod  
    def _from_dict(cls, data: dict) -> "BPETokenizer":  
        fmt = data.get("format", "bpe-v1")  
        if fmt != "bpe-v1":  
            raise ValueError(f"unsupported format: {fmt}")  
        saved = data.get("pattern")  
        if saved is not None and saved != _PATTERN:  
            print("[BPE] warning: saved pre-tokenizer pattern differs from the one in "  
                  "use (e.g. `regex` installed/missing); encodings may not match training.")  
        tok = cls()  
        tok.merges = {(int(a), int(b)): int(nid) for a, b, nid in data["merges"]}  
        tok.special_tokens = {str(k): int(v) for k, v in data.get("special_tokens", {}).items()}  
        tok._build_vocab_tables()  
        return tok  
  
    def save(self, path: "str | Path"):  
        Path(path).write_text(json.dumps(self._to_dict()), encoding="utf-8")  
  
    @classmethod  
    def load(cls, path: "str | Path") -> "BPETokenizer":  
        data = json.loads(Path(path).read_text(encoding="utf-8"))  
        return cls._from_dict(data)  
  
    # ------------------------------------------------------------ properties  
    @property  
    def vocab_size(self) -> int:  
        if not self.vocab:  
            self._build_vocab_tables()  
        return max(self.vocab) + 1  
