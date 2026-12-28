# The reading times on the shelf at the end of a lesson (_includes/course_shelf.liquid).
#
# While a lesson is laid out, the lessons after it aren't converted yet, so their words can't be counted. The template
# leaves <data value="/blog/..."></data> in place of the minutes, and here, when every text is ready, the number is put
# in, counted the way a post counts its own (_layouts/post.liquid).
module CourseShelf
  MINUTES = %r{<data value="([^"]+)"></data>}

  class Counter
    include Liquid::StandardFilters
    include Jekyll::Filters

    def minutes(html)
      number_of_words(strip_html(html)) / 180 + 1
    end
  end
end

Jekyll::Hooks.register :site, :post_render do |site|
  texts = site.posts.docs + Languages::OTHER.flat_map { |lang| site.collections[lang]&.docs || [] }
  by_url = texts.to_h { |text| [text.url, text] }
  counter = CourseShelf::Counter.new
  minutes = Hash.new { |known, url| known[url] = counter.minutes(by_url.fetch(url).content) }
  texts.each do |text|
    next unless text.output&.include?('class="course-shelf"')
    text.output = text.output.gsub(CourseShelf::MINUTES) { minutes[Regexp.last_match(1)].to_s }
  end
end
