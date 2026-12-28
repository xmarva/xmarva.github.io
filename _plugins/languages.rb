# The Russian version of the site.
#
# A Russian text is a file of the collection _ru/ (see _config.yml) at the address of the English one with /ru in front:
# /blog/2025/antonio-damasio/ and /ru/blog/2025/antonio-damasio/. Pages (the home page, say) are in _pages/ru/. The
# templates take their words from _data/words.yml by the page's language (_includes/lang.liquid).
#
# This plugin
# - finds for every page its version in the other language: page.translations = {"en" => url, "ru" => url}, read by the
#   switch in the header and by hreflang in the head;
# - in a Russian text, leads links to the site's own pages to their Russian version where there is one, and marks those
#   that lead to an English page with hreflang="en";
# - does the same for links to the author's two other sites (AUTHOR_SITES);
# - sets the Russian text with non-breaking spaces after short words;
# - gives the templates two filters, date_in and count_in.
module Languages
  PREFIX = "/ru"
  SHARED = %w[_styles hide_header own_heading address og_image].freeze # a Russian page takes these from the English one
  MONTHS = %w[январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь].freeze
  MONTHS_OF = %w[января февраля марта апреля мая июня июля августа сентября октября ноября декабря].freeze

  # The author's other sites. evakoroleva.com has every page in Russian. korolevalab.com has no Russian: a link to it goes
  # without a referrer, so that the site takes the reader for a new visitor and chooses the language by the country
  # (worker/language.js).
  AUTHOR_SITES = %r{<a\b[^>]*?\shref="https://(evakoroleva|korolevalab)\.com(/[^"]*)"}

  def self.clean(url)
    url.sub(%r{index\.html\z}, "")
  end

  # the Russian form for a number: 1 пост, 2 поста, 5 постов
  def self.form(number, one, few, many)
    n = number.to_i.abs
    return many if (11..14).cover?(n % 100)
    case n % 10
    when 1 then one
    when 2..4 then few
    else many
    end
  end

  class Generator < Jekyll::Generator
    safe true
    priority :low # after the plugins that add pages

    def generate(site)
      items = site.pages + site.posts.docs + (site.collections["ru"]&.docs || [])
      by_url = items.to_h { |item| [Languages.clean(item.url), item] }
      by_url.each do |url, russian|
        next unless url.start_with?("#{PREFIX}/")
        russian.data["lang"] = "ru"
        english_url = url.delete_prefix(PREFIX)
        english = by_url[english_url]
        raise "#{url}: no English page at #{english_url}" unless english
        [russian, english].each { |item| item.data["translations"] = { "en" => english_url, "ru" => url } }
        SHARED.each { |key| russian.data[key] = english.data[key] if russian.data[key].nil? && english.data[key] }
      end
      site.config["russian_urls"] = by_url.keys.select { |url| url.start_with?("#{PREFIX}/") }
    end
  end

  def self.localize(doc)
    known = doc.site.config["russian_urls"] || []
    doc.output = doc.output.gsub(%r{<a\b[^>]*?\shref="(/[^"#]*)(#[^"]*)?"[^>]*>}) do |tag|
      path, anchor = Regexp.last_match(1), Regexp.last_match(2)
      next tag if path.start_with?("//", "/assets/", "#{PREFIX}/") || path.end_with?(".xml") || tag.include?("hreflang=")
      if known.include?(PREFIX + path)
        tag.sub(%(href="#{path}#{anchor}"), %(href="#{PREFIX}#{path}#{anchor}"))
      else
        tag.sub(%(href="#{path}#{anchor}"), %(href="#{path}#{anchor}" hreflang="en"))
      end
    end
    doc.output = doc.output.gsub(AUTHOR_SITES) do |tag|
      site, path = Regexp.last_match(1), Regexp.last_match(2)
      next %(#{tag} referrerpolicy="no-referrer") if site == "korolevalab"
      path.start_with?("#{PREFIX}/") ? tag : tag.sub(%(#{site}.com/), %(#{site}.com#{PREFIX}/))
    end
  end

  # Russian typography: a short word (в, с, и, на, не) stays on the line of the next one, and же, ли, бы on the line of
  # the word before them. Code, formulas and scripts stay as they are.
  KEEP = %r{<(pre|code|script|style|svg|textarea)\b.*?</\1>|<!--.*?-->|<[^>]*>|\\\(.*?\\\)|\\\[.*?\\\]}m
  AFTER = /(?<=[\p{Cyrillic}»])[ \n]+(?=(?:же|ли|бы|ж|б)(?!\p{L}))/i
  SHORT = /(?<![\p{L}\p{N}\u00a0-])(?!(?:же|ли|бы|ж|б)[ \n])(\p{Cyrillic}{1,2})[ \n]+(?=\S)/i
  # and a number stays whole: 16 777 216, 40 ГБ, 2,8 млрд, 12 %, 320 ГБ/с
  THOUSANDS = /(?<![\p{L}\d.,])\d{1,3}(?:[ \n]\d{3})+(?!\d)/
  UNIT = /(?<=\d)[ \n]+(?=(?:%|[ГМКТ]?Б|[ГМК]бит|млн|млрд|трлн|тыс|мс|мкс|нс|мм|см|км|кг|к?Гц|Вт|В|мВ)(?![\p{L}]))/
  DASH = /[ \n]+(?=—(?:[ \n]|\z))/ # a dash never begins a line
  SPEED = %r{(?<=Б|бит)/(?=с(?!\p{L}))}

  def self.typeset(html)
    head, mark, body = html.partition(/<body\b/)
    out = +""
    rest = body
    while (found = KEEP.match(rest))
      out << nbsp(found.pre_match) << found[0]
      rest = found.post_match
    end
    head + mark + out + nbsp(rest)
  end

  def self.nbsp(text)
    text.gsub(DASH, "\u00a0").gsub(AFTER, "\u00a0").gsub(SHORT, "\\1\u00a0").gsub(THOUSANDS) { |n| n.gsub(/[ \n]/, "\u00a0") }
        .gsub(UNIT, "\u00a0").gsub(SPEED, "/\u2060")
  end

  module Filters
    # date_in: "ru", "%B %-d, %Y" gives 19 июня 2025; in English it is the date filter itself
    def date_in(input, lang, format)
      return date(input, format) unless lang == "ru"
      month = date(input, "%-m").to_i - 1
      day, year = date(input, "%-d"), date(input, "%Y")
      format.include?("%-d") ? "#{day} #{MONTHS_OF[month]} #{year}" : "#{MONTHS[month].capitalize} #{year}"
    end

    # count_in: words, where words = [one, few, many] in Russian and [one, many] in English
    def count_in(number, words)
      word = words.size == 3 ? Languages.form(number, *words) : (number.to_i == 1 ? words[0] : words[1])
      "#{number} #{word}"
    end
  end
end

Liquid::Template.register_filter(Languages::Filters)

Jekyll::Hooks.register %i[pages documents], :post_render do |item|
  next unless item.data["lang"] == "ru" && item.output_ext == ".html"
  Languages.localize(item)
  item.output = Languages.typeset(item.output)
end
