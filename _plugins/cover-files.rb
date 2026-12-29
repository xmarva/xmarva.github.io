# The covers that exist, by path, for _includes/cover_img.liquid: a page shows dozens of them, and looking each one up
# in the list of all the site's files takes long.
Jekyll::Hooks.register :site, :post_read do |site|
  covers = site.static_files.map(&:relative_path).select { |path| path.match?(%r{\A/assets/posts/.*/cover[^/]*\z}) }
  site.data["cover_files"] = covers.to_h { |path| [path, true] }
end
