# On the pages of the glossary and in the cards over its terms every sentence is a paragraph of its own.
#
#   {{ page.answer | sentences }}         the sentences of a text, one under another, for assets/json/previews.json
#   {{ page.answer | sentence_lines }}    the same as HTML, <p> after <p>, for _layouts/term.liquid
#
# In the text of a page the paragraphs, the items of lists and the captions are divided when the page is built. The
# paragraphs made out of one stand closer together (`data-next` in _sass/_glossary.scss), so what belongs together is seen.
# A sentence is never cut inside a link, emphasis, a formula, quotation marks or brackets.
module Sentences
  PIECE = %r{\\\(.*?\\\)|<(/?)([a-zA-Z][\w-]*)[^>]*>|[^<\\]+|.}m
  OPEN = "«“„(["
  CLOSE = "»”“)]"
  # words that end with a full stop in the middle of a sentence
  SHORT = /(?:^|[^\p{L}\p{N}])(?:Dr|Mr|Mrs|Ms|St|vs|al|No|Fig|cf|approx|e\.g|i\.e|Sr|Sra|Dra|Ud|Uds|EE|UU|EE\. ?UU|p\. ?ej|núm|pág|т\. ?е|т\. ?д|т\. ?п|т|др|г|гг|в|вв|см|рис|стр|напр|им|тыс|руб|[A-ZА-Я]\.[ \u00a0]?[A-ZА-Я])\.\z/
  # small letters a sentence may begin with
  NAMES = /\A(?:vLLM|chrF|fMRI|фМРТ|gpt-|bge|pip|llama\.cpp|spaCy|word2vec)/
  INLINE = %w[a em strong b i code span sub sup abbr q s small mark br].freeze

  # the text (it may hold inline tags) as a list of sentences
  def self.split(text)
    out = [+""]
    tags = 0
    quotes = 0
    text.scan(PIECE) do
      piece = Regexp.last_match(0)
      closing, name = Regexp.last_match.captures
      if name
        tags += closing.empty? ? 1 : -1 unless piece.end_with?("/>") || name == "br"
        out.last << piece
        next
      end
      if piece.start_with?("\\(")
        out.last << piece
        next
      end
      rest = piece
      until rest.empty?
        at = rest =~ /\s+/
        unless at
          quotes = depth(rest, quotes)
          out.last << rest
          break
        end
        word = rest[0...at]
        gap = Regexp.last_match(0)
        rest = Regexp.last_match.post_match
        quotes = depth(word, quotes)
        out.last << word
        if tags.zero? && quotes.zero? && ending?(out.last) && beginning?(rest)
          out << +""
        else
          out.last << gap
        end
      end
    end
    out.map(&:strip).reject(&:empty?)
  end

  def self.depth(word, quotes)
    word.each_char do |sign|
      if OPEN.include?(sign) then quotes += 1
      elsif CLOSE.include?(sign) then quotes = [quotes - 1, 0].max
      end
    end
    quotes
  end

  def self.ending?(so_far)
    plain = so_far.gsub(/<[^>]+>/, "")
    plain =~ /[.!?…][»”’")\]]*\z/ && plain !~ SHORT && plain !~ /\A\d+\.\z/
  end

  # an empty rest means that a tag or a formula follows, and a sentence may begin with either
  def self.beginning?(rest)
    rest.empty? || rest =~ /\A[«“"'(\[¿¡]*[\p{Lu}\p{N}−√]/ || rest =~ NAMES
  end

  # paragraphs, items of lists and captions of a page
  def self.page(html)
    html = html.gsub(%r{<p>((?:(?!</?p\b).)*?)</p>}m) do
      whole = Regexp.last_match(0)
      parts = inline?(Regexp.last_match(1)) ? split(Regexp.last_match(1)) : []
      parts.size > 1 ? lines(parts) : whole
    end
    html = html.gsub(%r{(<figcaption[^>]*>)(.*?)(</figcaption>)}m) do
      open, inside, close = Regexp.last_match.captures
      parts = inline?(inside) ? split(inside) : []
      parts.size > 1 ? open + lines(parts) + close : open + inside + close
    end
    html.gsub(%r{<li>((?:(?!</?(?:li|p|ul|ol)\b).)*?)</li>}m) do
      whole = Regexp.last_match(0)
      parts = inline?(Regexp.last_match(1)) ? split(Regexp.last_match(1)) : []
      parts.size > 1 ? "<li>#{lines(parts)}</li>" : whole
    end
  end

  def self.inline?(html)
    html.scan(%r{</?([a-zA-Z][\w-]*)}).flatten.all? { |name| INLINE.include?(name.downcase) }
  end

  def self.lines(parts)
    parts.each_with_index.map { |part, k| k.zero? ? "<p>#{part}</p>" : "<p data-next>#{part}</p>" }.join("\n")
  end

  module Filters
    def sentences(text)
      Sentences.split(text.to_s).join("\n")
    end

    def sentence_lines(text)
      Sentences.lines(Sentences.split(text.to_s))
    end
  end
end

Liquid::Template.register_filter(Sentences::Filters)

Jekyll::Hooks.register :pages, :post_convert do |page|
  next unless page.data["term"] && page.output_ext == ".html"
  page.content = Sentences.page(page.content)
end
