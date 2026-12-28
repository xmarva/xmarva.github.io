# The Russian and Spanish versions of the site.
#
# A Russian text is a file of the collection _ru/ (see _config.yml) at the address of the English one with /ru in front:
# /blog/2025/antonio-damasio/ and /ru/blog/2025/antonio-damasio/. Pages (the home page, say) are in _pages/ru/. Spanish
# is the same with es. The templates take their words from _data/words.yml by the page's language (_includes/lang.liquid),
# the names of courses and topics from _data/ru.yml and _data/es.yml.
#
# This plugin
# - finds for every page its versions in the other languages: page.translations = {"en" => url, "ru" => url, "es" => url},
#   read by the switch in the header and by hreflang in the head;
# - in a translated text, leads links to the site's own pages to their version in its language where there is one, and
#   marks those that lead to an English page with hreflang="en";
# - does the same for links to the author's two other sites (AUTHOR_SITES);
# - sets the text with non-breaking spaces, in Russian after short words, in both inside numbers;
# - gives the templates two filters, date_in and count_in.
module Languages
  OTHER = %w[ru es].freeze
  SHARED = %w[_styles hide_header own_heading address og_image].freeze # a translated page takes these from the English one
  MONTHS = %w[январь февраль март апрель май июнь июль август сентябрь октябрь ноябрь декабрь].freeze
  MONTHS_OF = %w[января февраля марта апреля мая июня июля августа сентября октября ноября декабря].freeze
  SPANISH_MONTHS = %w[enero febrero marzo abril mayo junio julio agosto septiembre octubre noviembre diciembre].freeze

  # The author's other sites. evakoroleva.com has every page in Russian and in Spanish. korolevalab.com is in Spanish but
  # not in Russian: a Russian page links to it without a referrer, so that the site takes the reader for a new visitor
  # and chooses the language by the country (worker/language.js).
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
      items = site.pages + site.posts.docs + OTHER.flat_map { |lang| site.collections[lang]&.docs || [] }
      by_url = items.to_h { |item| [Languages.clean(item.url), item] }
      OTHER.each do |lang|
        by_url.each do |url, translated|
          next unless url.start_with?("/#{lang}/")
          translated.data["lang"] = lang
          english_url = url.delete_prefix("/#{lang}")
          english = by_url[english_url]
          raise "#{url}: no English page at #{english_url}" unless english
          # one hash for all the versions of a page
          translated.data["translations"] = english.data["translations"] ||= { "en" => english_url }
          english.data["translations"][lang] = url
          SHARED.each { |key| translated.data[key] = english.data[key] if translated.data[key].nil? && english.data[key] }
        end
      end
      site.config["translated_urls"] = by_url.keys.select { |url| url.start_with?(*OTHER.map { |lang| "/#{lang}/" }) }
    end
  end

  def self.localize(doc)
    known = doc.site.config["translated_urls"] || []
    lang = doc.data["lang"]
    prefix = "/#{lang}"
    # a link may also carry the site's own address, as in the lessons, whose text is a notebook too
    own = Regexp.escape(doc.site.config["url"].to_s)
    doc.output = doc.output.gsub(%r{(?<=<a )([^>]*?\bhref=")#{own}(/[^"#]*)}) do |link|
      known.include?(prefix + Regexp.last_match(2)) ? Regexp.last_match(1) + Regexp.last_match(2) : link
    end
    doc.output = doc.output.gsub(%r{<a\b[^>]*?\shref="(/[^"#]*)(#[^"]*)?"[^>]*>}) do |tag|
      path, anchor = Regexp.last_match(1), Regexp.last_match(2)
      next tag if path.start_with?("//", "/assets/", "#{prefix}/") || path.end_with?(".xml") || tag.include?("hreflang=")
      if known.include?(prefix + path)
        tag.sub(%(href="#{path}#{anchor}"), %(href="#{prefix}#{path}#{anchor}"))
      else
        tag.sub(%(href="#{path}#{anchor}"), %(href="#{path}#{anchor}" hreflang="en"))
      end
    end
    doc.output = doc.output.gsub(AUTHOR_SITES) do |tag|
      site, path = Regexp.last_match(1), Regexp.last_match(2)
      next %(#{tag} referrerpolicy="no-referrer") if site == "korolevalab" && lang == "ru"
      path.start_with?("#{prefix}/") ? tag : tag.sub(%(#{site}.com/), %(#{site}.com#{prefix}/))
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

  # In Spanish a number stays whole too, and so does what is measured: 10 000, 40 GB, 8 mil millones, 320 GB/s
  SPANISH_UNIT = /(?<=\d)[ \n]+(?=(?:[GMKT]?B|[GMk]bits?|bits?|bytes|mil|millones|mm|cm|km|kg|k?Hz|ms|µs|ns|W|V|mV|horas?|°)(?![\p{L}]))/

  def self.typeset(html, lang)
    head, mark, body = html.partition(/<body\b/)
    out = +""
    rest = body
    while (found = KEEP.match(rest))
      out << nbsp(found.pre_match, lang) << found[0]
      rest = found.post_match
    end
    head + mark + out + nbsp(rest, lang)
  end

  def self.nbsp(text, lang)
    return text.gsub(THOUSANDS) { |n| n.gsub(/[ \n]/, "\u00a0") }.gsub(SPANISH_UNIT, "\u00a0") if lang == "es"
    text.gsub(DASH, "\u00a0").gsub(AFTER, "\u00a0").gsub(SHORT, "\\1\u00a0").gsub(THOUSANDS) { |n| n.gsub(/[ \n]/, "\u00a0") }
        .gsub(UNIT, "\u00a0").gsub(SPEED, "/\u2060")
  end

  module Filters
    # date_in: "ru", "%B %-d, %Y" gives 19 июня 2025, "es" 19 de junio de 2025; in English it is the date filter itself
    def date_in(input, lang, format)
      return date(input, format) unless OTHER.include?(lang)
      month = date(input, "%-m").to_i - 1
      day, year = date(input, "%-d"), date(input, "%Y")
      if lang == "es"
        name = SPANISH_MONTHS[month]
        return format.include?("%-d") ? "#{day} de #{name} de #{year}" : "#{name.capitalize} de #{year}"
      end
      format.include?("%-d") ? "#{day} #{MONTHS_OF[month]} #{year}" : "#{MONTHS[month].capitalize} #{year}"
    end

    # count_in: words, where words = [one, few, many] in Russian and [one, many] in English and Spanish
    def count_in(number, words)
      word = words.size == 3 ? Languages.form(number, *words) : (number.to_i == 1 ? words[0] : words[1])
      "#{number} #{word}"
    end
  end
end

Liquid::Template.register_filter(Languages::Filters)

Jekyll::Hooks.register %i[pages documents], :post_render do |item|
  next unless Languages::OTHER.include?(item.data["lang"]) && item.output_ext == ".html"
  Languages.localize(item)
  item.output = Languages.typeset(item.output, item.data["lang"])
end
