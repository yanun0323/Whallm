#pragma once
#import <Foundation/Foundation.h>

namespace wd {

inline bool pinned_checkpoint(NSDictionary* manifest) {
  const auto matches = [&](NSString* kind, NSString* model_id, NSString* revision) {
    return [kind isEqual:manifest[@"modelKind"]] && [model_id isEqual:manifest[@"modelID"]] &&
           [revision isEqual:manifest[@"revision"]];
  };
  return matches(@"deepseek-v4.1", @"deepseek-ai/DeepSeek-V4.1-Flash",
                 @"dba1be0a40aa45a94ad051997016db3960a90277") ||
         matches(@"deepseek-v4.1-1017", @"deepseek-ai/DeepSeek-V4.1-Flash-1017",
                 @"1bae0e1088993b9b82de08f59de5be5a34e42170") ||
         matches(@"deepseek-v4.1-1214", @"deepseek-ai/DeepSeek-V4.1-Flash-1214",
                 @"1589ebaad349c28fa53ee02584ff0b48c1728522") ||
         matches(@"deepseek-v4.1-1214-uncensored", @"OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored",
                 @"7b60ecce700e218b50989e5863c0dc64b075b9a8");
}

}  // namespace wd
