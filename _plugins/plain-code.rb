# Code without the highlighter's tags, for the feed: a reader app has no colours for them, and in the longest lessons they
# take more room than the text. {{ post.content | plain_code }}
module PlainCode
  def plain_code(html)
    html.to_s.gsub(%r{<pre\b.*?</pre>}m) { |block| block.gsub(%r{</?span\b[^>]*>}, "") }
  end
end

Liquid::Template.register_filter(PlainCode)
