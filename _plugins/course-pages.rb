# A page for every course in _data/courses.yml with `show: true`, at /teaching/<slug>/, laid out by
# _layouts/course.liquid. Adding a course to the data file is enough to publish its page.
#
# Each shown course also gets, for the templates:
# - `url`, the address of its page, which the lessons, the blog's rows and the markup link to;
# - `number`, its place on the route on /teaching/.
# In the other languages the same courses are `courses_in.ru` and `courses_in.es` (texts from _data/ru.yml and _data/es.yml,
# addresses with /ru or /es in front) and have the same pages under /ru/teaching/ and /es/teaching/.
# The page takes its title and search snippet from the course, its picture for link previews from the course's card
# (bin/course-card.py draws them), and the date of the newest lesson as its last change (for sitemap.xml); /teaching/
# gets the date of the newest lesson of all.
module CoursePages
  class Generator < Jekyll::Generator
    safe true
    priority :high # before the generators that list pages

    def generate(site)
      posts = site.posts.docs.to_h { |post| [post.url, post] }
      shown = (site.data["courses"] || []).select { |course| course["show"] }
      shown.each_with_index do |course, k|
        slug = course["slug"] or raise "course #{course['id']}: no slug in _data/courses.yml"
        course["url"] = "/teaching/#{slug}/"
        course["number"] = k + 1
        lessons = (course["lessons"] || []).select { |lesson| lesson["url"] }
        missing = lessons.map { |lesson| lesson["url"] }.reject { |url| posts.key?(url) }
        raise "course #{course['id']}: no post at #{missing.join(', ')}" unless missing.empty?
        newest = lessons.map { |lesson| posts[lesson["url"]] }.max_by(&:date)

        page = Jekyll::PageWithoutAFile.new(site, site.source, "teaching/#{slug}", "index.html")
        page.data.merge!(
          "layout" => "course",
          "course_id" => course["id"],
          "title" => course["title"],
          "description" => course["summary"],
          "seo_title" => course["seo_title"],
          "seo_description" => course["seo_description"]
        )
        # the course's own card (bin/course-card.py), or else the newest lesson's cover
        card = "assets/img/teaching/card-#{slug}.png"
        if File.exist?(File.join(site.source, card))
          page.data["og_image"] = "#{site.config['url']}/#{card}"
          page.data["og_image_alt"] = "#{course['title']}, a course by #{site.config['first_name']} #{site.config['last_name']}"
        elsif newest&.data&.fetch("og_image", nil)
          page.data["og_image"] = newest.data["og_image"]
        end
        page.data["last_modified_at"] = newest.data["last_updated"] || newest.date if newest
        site.pages << page
      end
      site.data["courses_in"] = {}
      Languages::OTHER.each { |lang| translated(site, shown, lang) }
      dates = shown.flat_map { |course| course["lessons"] || [] }.filter_map { |lesson| posts[lesson["url"]]&.date }
      catalog = site.pages.find { |page| page.url == "/teaching/" }
      catalog.data["last_modified_at"] = dates.max if catalog && !dates.empty?
    end

    BY = { "ru" => "Курс «%s» Евы Королевой", "es" => "Curso «%s», de Eva Koroleva" }.freeze

    def translated(site, shown, lang)
      texts = (site.collections[lang]&.docs || []).map(&:url)
      courses = shown.map do |course|
        words = site.data[lang]["courses"][course["id"]]
        lessons = course["lessons"].each_with_index.map do |lesson, k|
          url = lesson["url"]
          url = "/#{lang}#{url}" if url && texts.include?("/#{lang}#{url}")
          lesson.merge("title" => words["lessons"][k], "about" => words["notes"][k], "url" => url,
                       "spine" => words["spines"][k],
                       "short" => words["short"][k].to_s.empty? ? nil : words["short"][k])
        end
        parts = (course["parts"] || []).each_with_index.map { |part, k| part.merge("title" => words["parts"][k]) }
        texts_of = words.slice("title", "badge", "summary", "about", "before", "level", "seo_title", "seo_description")
        course.merge(texts_of).merge("lessons" => lessons, "parts" => parts, "url" => "/#{lang}#{course['url']}")
      end
      site.data["courses_in"][lang] = courses
      courses.each do |course|
        english = site.pages.find { |page| page.url == course["url"].delete_prefix("/#{lang}") }
        page = Jekyll::PageWithoutAFile.new(site, site.source, "#{lang}/teaching/#{course['slug']}", "index.html")
        card = "assets/img/teaching/card-#{lang}-#{course['slug']}.png"
        card = File.exist?(File.join(site.source, card)) ? "#{site.config['url']}/#{card}" : english.data["og_image"]
        page.data.merge!(
          "layout" => "course",
          "lang" => lang,
          "course_id" => course["id"],
          "title" => course["title"],
          "description" => course["summary"],
          "seo_title" => course["seo_title"],
          "seo_description" => course["seo_description"],
          "og_image" => card,
          "og_image_alt" => format(BY[lang], course["title"]),
          "last_modified_at" => english.data["last_modified_at"]
        )
        site.pages << page
      end
    end
  end
end
