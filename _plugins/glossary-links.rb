# The first mention of a term of the glossary in a post becomes a link to the term's page, underlined with dots;
# assets/js/link-previews.js shows the definition when it is hovered. A term takes part when it has `match` in
# _data/glossary.yml, a regular expression for each language.
#
# The mention is looked for in the running text: headings, code, links, tables, figures, quotations, the summary at the
# top (aside) and formulas are passed over. A post can refuse with `glossary_links: false`. The pages of the glossary
# get the same links to the other terms.
module GlossaryLinks
  PASS = %w[a h1 h2 h3 h4 h5 h6 pre code table figure figcaption blockquote aside button svg script style sup textarea].freeze
  PIECE = %r{<!--.*?-->|<(/?)([a-zA-Z][\w-]*)[^>]*>|\\\(.*?\\\)|\\\[.*?\\\]|(?:(?!\\[(\[])[^<])+|.}m

  def self.terms(site, lang)
    @terms ||= {}
    @terms[lang] ||= (site.data["glossary"] || []).flat_map { |topic| topic["terms"] }.select { |term| term["match"] }.map do |term|
      ["/glossary/#{term['id']}/", /(?<![\p{L}\p{N}_-])(?:#{term['match'][lang]})(?![\p{L}\p{N}_-])/i]
    end
  end

  def self.link(html, terms)
    waiting = terms.dup
    depth = 0
    html.gsub(PIECE) do |piece|
      name = Regexp.last_match(2)
      if name
        depth += Regexp.last_match(1).empty? ? 1 : -1 if PASS.include?(name.downcase) && !piece.end_with?("/>")
        waiting.reject! { |url, _| piece.include?(%(href="#{url})) } # the author has linked it already
        next piece
      end
      next piece if waiting.empty? || depth.positive? || piece.start_with?("<", "\\")
      # one mention at a time, the earliest and the longest first, so that a link never lands inside another
      out = +""
      rest = piece
      while (found = waiting.filter_map { |url, words| (at = words.match(rest)) && [at, url] }.min_by { |at, _| [at.begin(0), -at[0].length] })
        at, url = found
        out << at.pre_match << %(<a class="gl-word" href="#{url}">#{at[0]}</a>)
        rest = at.post_match
        waiting.reject! { |other, _| other == url }
      end
      out + rest
    end
  end
end

Jekyll::Hooks.register :documents, :post_convert do |doc|
  next unless doc.url.include?("/blog/") && doc.data["glossary_links"] != false
  doc.content = GlossaryLinks.link(doc.content, GlossaryLinks.terms(doc.site, doc.data["lang"] || "en"))
end

Jekyll::Hooks.register :pages, :post_convert do |page|
  next unless page.data["term"] && page.output_ext == ".html"
  own = "/glossary/#{page.data['term']}/"
  terms = GlossaryLinks.terms(page.site, page.data["lang"] || "en").reject { |url, _| url == own }
  page.content = GlossaryLinks.link(page.content, terms)
end
