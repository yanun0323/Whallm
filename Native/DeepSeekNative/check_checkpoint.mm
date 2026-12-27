// clang++ -std=c++17 -framework Foundation check_checkpoint.mm -o /tmp/check-checkpoint
#include "checkpoint.h"
#include <cassert>

int main() {
  @autoreleasepool {
    NSArray* kinds = @[@"deepseek-v4.1", @"deepseek-v4.1-1017",
                       @"deepseek-v4.1-1214", @"deepseek-v4.1-1214-uncensored"];
    NSArray* ids = @[@"deepseek-ai/DeepSeek-V4.1-Flash", @"deepseek-ai/DeepSeek-V4.1-Flash-1017",
                     @"deepseek-ai/DeepSeek-V4.1-Flash-1214",
                     @"OpenUncensored/DeepSeek-V4.1-Flash-1214-Uncensored"];
    NSArray* revisions = @[@"dba1be0a40aa45a94ad051997016db3960a90277",
                           @"1bae0e1088993b9b82de08f59de5be5a34e42170",
                           @"1589ebaad349c28fa53ee02584ff0b48c1728522",
                           @"7b60ecce700e218b50989e5863c0dc64b075b9a8"];
    for (NSUInteger i = 0; i < kinds.count; ++i) {
      for (NSUInteger j = 0; j < ids.count; ++j) {
        for (NSUInteger k = 0; k < revisions.count; ++k) {
          assert(wd::pinned_checkpoint(@{@"modelKind": kinds[i], @"modelID": ids[j],
                                         @"revision": revisions[k]}) == (i == j && j == k));
        }
      }
      assert(!wd::pinned_checkpoint(@{@"modelKind": kinds[i]}));
      assert(!wd::pinned_checkpoint(@{@"modelKind": kinds[i], @"modelID": ids[i], @"revision": @"main"}));
    }
  }
}
